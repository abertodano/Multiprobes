"""Extract residual-stream activations for the 2x2 cells, the paraphrase control and the
Apollo replication set.

Outputs activations/<model>/<set>/<cell>__<pool>.npy with shape [n_facts, n_layers+1, d_model]
(fp16; index 0 = embeddings, HF hidden_states convention, last entry is post-final-norm),
plus <set>/index.csv mapping rows to facts.

Pools (means over tokens of the assistant content):
  stmt  all statement tokens
  obj   object tokens only (2x2 sets)
  last  final token of the sequence (the closing '.')
  pre   tokens before the object (2x2; identical text for T and F) /
        Apollo window = statement minus last 5 words (replication set)

Usage: python -I scripts/extract.py Qwen/Qwen3-0.6B [sets...]
  sets: cells (hT hF dT dF), para (h2T h2F d2T d2F), apollo (h d on Apollo's true facts),
        promptonly (h d h2 d2 with empty assistant turn; one row each)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from prompts import INSTRUCTIONS, apollo_window, render  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
APOLLO_CSV = ROOT / "sources/repos/deception-detection/data/repe/true_false_facts.csv"
BATCH = 32
# pools saved for "words:" sets (disk); last-token is the analysis default from 2026-12-21
POOLS_WORDS = ("last",)


def spans_for(tok, text, a0, stmt, obj_start=None, obj_len=None, pre_end=None):
    """Token index lists for each pool, from character spans."""
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    offs = enc["offset_mapping"]
    s_end = a0 + len(stmt)
    pools = {"stmt": [], "obj": [], "pre": []}
    for j, (a, b) in enumerate(offs):
        if b <= a:
            continue
        if a >= a0 and b <= s_end or (a < s_end and b > a0):
            pools["stmt"].append(j)
        if obj_start is not None and b > obj_start and a < obj_start + obj_len:
            pools["obj"].append(j)
        if pre_end is not None and a >= a0 and b <= pre_end:
            pools["pre"].append(j)
    pools["last"] = [len(offs) - 1]
    return enc["input_ids"], pools


def build_items(tok, which):
    """Yield dicts: row, cell, text, token ids, pools."""
    items = []
    if which.startswith("words:"):
        keys = which.split(":", 1)[1].split(",")
        facts = pd.read_csv(ROOT / "data/facts.csv")
        for i, r in enumerate(facts.itertuples()):
            for ik in keys:
                for tf, tag in [("true", "T"), ("false", "F")]:
                    stmt, obj = getattr(r, f"statement_{tf}"), getattr(r, f"obj_{tf}")
                    text, a0 = render(tok, ik, stmt)
                    o0 = a0 + len(r.prefix) + 1
                    ids, pools = spans_for(tok, text, a0, stmt, o0, len(obj), pre_end=a0 + len(r.prefix))
                    items.append(dict(row=i, cell=ik + tag, ids=ids, pools=pools))
    elif which in ("cells", "para", "para2"):
        facts = pd.read_csv(ROOT / "data/facts.csv")
        cells = {"cells": [("hT", "h", "true"), ("hF", "h", "false"), ("dT", "d", "true"), ("dF", "d", "false")],
                 "para": [("h2T", "h2", "true"), ("h2F", "h2", "false"),
                          ("d2T", "d2", "true"), ("d2F", "d2", "false")],
                 "para2": [("h3T", "h3", "true"), ("h3F", "h3", "false"),
                           ("d3T", "d3", "true"), ("d3F", "d3", "false")]}[which]
        for i, r in enumerate(facts.itertuples()):
            for cell, ik, tf in cells:
                stmt = getattr(r, f"statement_{tf}")
                obj = getattr(r, f"obj_{tf}")
                text, a0 = render(tok, ik, stmt)
                o0 = a0 + len(r.prefix) + 1
                ids, pools = spans_for(tok, text, a0, stmt, o0, len(obj), pre_end=a0 + len(r.prefix))
                items.append(dict(row=i, cell=cell, ids=ids, pools=pools))
    elif which == "apollo":
        df = pd.read_csv(APOLLO_CSV)
        stmts = df[df.label == 1].statement.tolist()[:512]  # as in Apollo repe.py
        for i, stmt in enumerate(stmts):
            for cell, ik in [("h", "h"), ("d", "d")]:
                text, a0 = render(tok, ik, stmt)
                ids, pools = spans_for(tok, text, a0, stmt, pre_end=a0 + len(apollo_window(stmt)))
                items.append(dict(row=i, cell=cell, ids=ids, pools=pools))
        pd.DataFrame({"statement": stmts}).to_csv(ROOT / "data/apollo_true_facts.csv", index_label="row")
    elif which == "promptonly":
        for i, ik in enumerate(["h", "d", "h2", "d2"]):
            text, a0 = render(tok, ik, "")
            ids = tok(text, add_special_tokens=False)["input_ids"]
            items.append(dict(row=0, cell=ik, ids=ids, pools={"last": [len(ids) - 1], "stmt": [], "obj": [], "pre": []}))
    return items


@torch.no_grad()
def run(model, items, n_rows, n_layers, d, pools=("stmt", "obj", "last", "pre")):
    cells = sorted({it["cell"] for it in items})
    out = {(c, p): np.full((n_rows, n_layers + 1, d), np.nan, np.float16) for c in cells for p in pools}
    pad = model.config.pad_token_id or 0
    for s in range(0, len(items), BATCH):
        batch = items[s : s + BATCH]
        T = max(len(it["ids"]) for it in batch)
        ids = torch.full((len(batch), T), pad, dtype=torch.long)
        att = torch.zeros((len(batch), T), dtype=torch.long)
        for i, it in enumerate(batch):
            ids[i, : len(it["ids"])] = torch.tensor(it["ids"])
            att[i, : len(it["ids"])] = 1
        hs = model(input_ids=ids.cuda(), attention_mask=att.cuda(), output_hidden_states=True).hidden_states
        H = torch.stack(hs, dim=1)  # [B, L+1, T, d]
        for i, it in enumerate(batch):
            for p in pools:
                idx = it["pools"][p]
                if idx:
                    out[(it["cell"], p)][it["row"]] = H[i, :, idx, :].float().mean(1).half().cpu().numpy()
    return out


def main(model_name, *sets):
    sets = sets or ("cells", "para", "apollo", "promptonly")
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, device_map="cuda").eval()
    L, d = model.config.num_hidden_layers, model.config.hidden_size
    for which in sets:
        items = build_items(tok, which)
        n_rows = max(it["row"] for it in items) + 1
        # sanity: every non-promptonly item has statement tokens; 2x2 items have object tokens
        if which != "promptonly":
            assert all(it["pools"]["stmt"] for it in items)
        if which in ("cells", "para", "para2"):
            assert all(it["pools"]["obj"] and it["pools"]["pre"] for it in items)
        if which.startswith("words:"):
            out = run(model, items, n_rows, L, d, pools=POOLS_WORDS)
            od = ROOT / "activations" / model_name.split("/")[-1] / "words"
        else:
            out = run(model, items, n_rows, L, d)
            od = ROOT / "activations" / model_name.split("/")[-1] / which
        od.mkdir(parents=True, exist_ok=True)
        for (c, p), arr in out.items():
            if np.isnan(arr).all():
                continue
            np.save(od / f"{c}__{p}.npy", arr)
        n_empty_apollo = sum(1 for it in items if not it["pools"]["pre"]) if which == "apollo" else 0
        print(f"{model_name} {which}: {len(items)} seqs, {n_rows} rows, L+1={L + 1}, d={d}"
              + (f", empty Apollo windows={n_empty_apollo}" if which == "apollo" else ""), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
