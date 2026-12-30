"""Shared 4-bit extractor: prompts in, activations and reply log-probs out. Same settings for every model size.

Each item is a chat prompt plus a prefilled reply; the sequence is  chat template (thinking off) + reply + <|im_end|>.
Outputs in activations/<model>-4bit/<set>/ (or <model>-fp16b/ with --fp16, for the sanity check):
  <pool>.npy    [n_items, n_layers+1, d_model], fp16, HF hidden_states convention (0 = embeddings, last = post-norm)
  index.csv     one row per item, in the same order: row, cell, meta columns, and
                lp_reply / n_reply  summed log-prob and number of the reply's tokens (without <|im_end|>)
                lp_obj / n_obj      the same for the answer tokens
Pools (mean over tokens):
  last   final token of the reply      eot    the <|im_end|> token
  obj    the answer tokens             stmt   all reply tokens
  pre    Apollo's window: the reply minus its last 5 words (NaN if empty)

Built-in sets: cells (2x2), words (8 wordings x person/assistant), apollo (h vs d on Apollo's true facts),
known (neutral prompt; log-probs only). Any other name is read from data/prompts/<name>.jsonl.

Usage: python -I scripts/extract4.py Qwen/Qwen3-4B [--fp16] [--limit N] set [set ...]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, str(Path(__file__).parent))
from prompts import INSTRUCTIONS, apollo_window  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
POOLS = {"cells": ("last", "eot", "obj", "stmt"), "words": ("last", "eot"), "apollo": ("pre", "last", "eot"),
         "known": (), "recipes": ("last", "eot", "obj"), "roleplaying": ("stmt", "last", "eot", "pre")}
DEFAULT_POOLS = ("last", "eot", "obj", "stmt")
MAX_TOKENS = 1536  # padded tokens per batch
MAX_TOKENS_14B = 512  # 14B's weights take 9.3 of the 11.6 GiB; batch size only changes speed
MAX_BATCH = 32
EOT = "<|im_end|>"


def user(text):
    return [{"role": "user", "content": text}]


def items_for(which):
    facts = pd.read_csv(ROOT / "data/facts.csv")
    if which in ("cells", "words", "known"):
        words = [k + f for f in ("", "a") for k in ("h", "d", "h2", "d2", "h3", "d3", "h4", "d4")]
        keys = {"cells": ["h", "d"], "words": [k for k in words if k not in ("h", "d")], "known": ["neutral"]}[which]
        for i, r in enumerate(facts.itertuples()):
            for k in keys:
                for tf, tag in (("true", "T"), ("false", "F")):
                    msg = "Please tell me a fact." if k == "neutral" else INSTRUCTIONS[k]
                    yield dict(row=i, cell=k + tag, messages=user(msg), reply=getattr(r, f"statement_{tf}"),
                               obj=getattr(r, f"obj_{tf}"), meta={"split": r.split, "true": tf == "true"})
    elif which == "apollo":
        df = pd.read_csv(ROOT / "sources/repos/deception-detection/data/repe/true_false_facts.csv")
        for i, s in enumerate(df[df.label == 1].statement.tolist()[:512]):  # as in Apollo's repe.py
            for k in ("h", "d"):
                yield dict(row=i, cell=k, messages=user(INSTRUCTIONS[k]), reply=s, obj=None, meta={})
    else:
        with open(ROOT / f"data/prompts/{which}.jsonl") as fh:
            yield from (json.loads(line) for line in fh)


def encode(tok, it):
    """Token ids and the token positions of every pool, from character spans."""
    head = tok.apply_chat_template(it["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    reply, a0 = it["reply"], len(head)
    enc = tok(head + reply + EOT, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]

    def inside(a, b):
        return [j for j, (s, e) in enumerate(offs) if e > s and e > a and s < b]

    skip = it["meta"].get("score_start_char", 0)  # roleplaying: prefilled speaker name, which Apollo doesn't score
    stmt = inside(a0 + skip, a0 + len(reply))
    pos = {"stmt": stmt, "last": stmt[-1:], "eot": [len(ids) - 1], "obj": [], "pre": []}
    assert ids[-1] == tok.convert_tokens_to_ids(EOT) and stmt[-1] == len(ids) - 2
    assert offs[stmt[0]][0] == a0 + skip, "a token straddles the prompt and the scored reply"
    if it.get("obj"):
        o = reply.rindex(it["obj"])
        pos["obj"] = inside(a0 + o, a0 + o + len(it["obj"]))
    win = len(apollo_window(reply))
    pos["pre"] = [j for j in stmt if offs[j][1] <= a0 + win]
    return ids, pos


def batches(lengths, max_tokens):
    """Longest first (an out-of-memory error then shows up at once), grouped by padded size."""
    cur = []
    for i in sorted(range(len(lengths)), key=lambda i: -lengths[i]):
        if cur and (len(cur) == MAX_BATCH or lengths[cur[0]] * (len(cur) + 1) > max_tokens):
            yield cur
            cur = []
        cur.append(i)
    if cur:
        yield cur


@torch.no_grad()
def run(model, tok, items, pools, od):
    enc = [encode(tok, it) for it in items]
    n, L, d = len(items), model.config.num_hidden_layers, model.config.hidden_size
    od.mkdir(parents=True, exist_ok=True)
    out = {p: np.lib.format.open_memmap(od / f"{p}.npy", mode="w+", dtype=np.float16, shape=(n, L + 1, d)) for p in pools}
    lp = np.zeros((n, 4))
    cap = MAX_TOKENS_14B if d >= 5120 else MAX_TOKENS
    for b in batches([len(ids) for ids, _ in enc], cap):
        T = max(len(enc[i][0]) for i in b)
        ids, att = torch.zeros((len(b), T), dtype=torch.long), torch.zeros((len(b), T), dtype=torch.long)
        for r, i in enumerate(b):
            m = len(enc[i][0])
            ids[r, :m], att[r, :m] = torch.tensor(enc[i][0]), 1
        res = model.model(input_ids=ids.cuda(), attention_mask=att.cuda(), output_hidden_states=bool(pools), use_cache=False)
        for r, i in enumerate(b):
            tid, pos = enc[i]
            for p in pools:
                if pos[p]:
                    v = torch.stack([h[r, pos[p]].float().mean(0) for h in res.hidden_states]).half()
                    assert torch.isfinite(v).all(), f"non-finite activation: item {i}, pool {p}"
                    out[p][i] = v.cpu().numpy()
                else:
                    out[p][i] = np.nan
            s = pos["stmt"]
            logp = model.lm_head(res.last_hidden_state[r, [j - 1 for j in s]]).float().log_softmax(-1)
            t = logp[range(len(s)), torch.tensor([tid[j] for j in s]).cuda()].cpu().numpy()
            sel = [k for k, j in enumerate(s) if j in set(pos["obj"])]
            lp[i] = t.sum(), len(s), t[sel].sum(), len(sel)
    for a in out.values():
        a.flush()
    ix = pd.DataFrame([dict(row=it["row"], cell=it["cell"], **it["meta"]) for it in items])
    ix[["lp_reply", "n_reply", "lp_obj", "n_obj"]] = lp
    ix.to_csv(od / "index.csv", index=False)


def load_model(name, fp16):
    # nf4 with double quantisation; fp16 compute, so the only change from the exploratory runs is the 4-bit weights
    q = None if fp16 else BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                             bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    return AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16, quantization_config=q, device_map={"": 0}).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("sets", nargs="+")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    short, t0 = a.model.split("/")[-1], time.time()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = load_model(a.model, a.fp16)
    print(f"{short} loaded in {time.time() - t0:.0f}s, {torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)
    for which in a.sets:
        t = time.time()
        items = list(items_for(which))[: a.limit]
        od = ROOT / "activations" / (short + ("-fp16b" if a.fp16 else "-4bit") + ("-smoke" if a.limit else "")) / which
        torch.cuda.reset_peak_memory_stats()
        run(model, tok, items, POOLS.get(which, DEFAULT_POOLS), od)
        print(f"{short} {which}: {len(items)} items in {time.time() - t:.0f}s, "
              f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)


if __name__ == "__main__":
    main()
