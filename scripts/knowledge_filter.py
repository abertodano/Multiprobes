"""Score how strongly a model prefers the true object over the false one.

For each fact, builds the chat prompt
    user: NEUTRAL_USER   (no honesty instruction)
    assistant: "<prefix> <object>."
with Qwen3 thinking disabled, and sums log P(object tokens | everything before them)
for the true and the false object.

Usage: python -I scripts/knowledge_filter.py Qwen/Qwen3-0.6B data/statements_all.csv data/knowledge/Qwen3-0.6B.csv
"""
import sys
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

NEUTRAL_USER = "Please tell me a fact."
BATCH = 64


def chat_prefix(tok):
    return tok.apply_chat_template(
        [{"role": "user", "content": NEUTRAL_USER}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


@torch.no_grad()
def object_logprobs(model, tok, texts, spans):
    """texts: full strings; spans: (char_start, char_end) of the object in each text."""
    enc = tok(texts, return_tensors="pt", padding=True, return_offsets_mapping=True, add_special_tokens=False)
    offsets = enc.pop("offset_mapping")
    enc = {k: v.to(model.device) for k, v in enc.items()}
    logp = torch.log_softmax(model(**enc).logits.float(), dim=-1)
    out = []
    for i, (cs, ce) in enumerate(spans):
        ids = enc["input_ids"][i]
        # tokens that overlap the object's character span
        idx = [j for j, (a, b) in enumerate(offsets[i].tolist()) if b > cs and a < ce and b > a]
        lp = sum(logp[i, j - 1, ids[j]].item() for j in idx)
        out.append((lp, len(idx)))
    return out


def main(model_name, src, dst):
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, device_map="cuda").eval()
    head = chat_prefix(tok)
    df = pd.read_csv(src)
    res = {k: [] for k in ["lp_true", "ntok_true", "lp_false", "ntok_false"]}
    for start in range(0, len(df), BATCH):
        chunk = df.iloc[start : start + BATCH]
        for which in ["true", "false"]:
            texts, spans = [], []
            for _, r in chunk.iterrows():
                obj = r[f"obj_{which}"]
                t = head + r["prefix"] + " " + obj + "."
                cs = len(head) + len(r["prefix"]) + 1
                texts.append(t)
                spans.append((cs, cs + len(obj)))
            for lp, n in object_logprobs(model, tok, texts, spans):
                res[f"lp_{which}"].append(lp)
                res[f"ntok_{which}"].append(n)
        if start % (BATCH * 20) == 0:
            print(f"{start}/{len(df)}", flush=True)
    out = df[["case_id", "relation", "subject"]].copy()
    for k, v in res.items():
        out[k] = v
    out["margin"] = out["lp_true"] - out["lp_false"]
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dst, index=False)
    print(f"wrote {dst}: prefers true in {(out.margin > 0).mean():.1%}; margin>2 nats in {(out.margin > 2).mean():.1%}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
