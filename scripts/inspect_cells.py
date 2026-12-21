"""Dump fully rendered 2x2 prompts for hand inspection.

Tokens are separated by '|'. Markers:
  [ ... ]   Apollo's scoring window (statement minus last 5 words)
  { ... }   the object tokens (where hT and hF actually differ)
Usage: python -I scripts/inspect_cells.py Qwen/Qwen3-0.6B data/statements_all.csv data/inspect/cells.txt [n]
"""
import sys
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from prompts import CELLS, apollo_window, render  # noqa: E402


def show(tok, text, a0, apollo_end, obj_span):
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    parts = []
    for tid, (a, b) in zip(enc["input_ids"], enc["offset_mapping"]):
        s = tok.decode([tid]).replace("\n", "\\n")
        if a >= a0 and b <= apollo_end:
            s = f"[{s}]"
        if b > obj_span[0] and a < obj_span[1]:
            s = f"{{{s}}}"
        parts.append(s)
    return "|".join(parts)


def main(model_name, src, dst, n=20):
    tok = AutoTokenizer.from_pretrained(model_name)
    df = pd.read_csv(src).sample(int(n), random_state=0)
    lines = [f"# model={model_name}  tokens separated by |, [..]=Apollo window, {{..}}=object tokens\n"]
    for _, r in df.iterrows():
        lines.append(f"## {r.relation}  {r.subject}   (T: {r.obj_true} / F: {r.obj_false})")
        for cell, (ik, which) in CELLS.items():
            stmt = r[f"statement_{which}"]
            text, a0 = render(tok, ik, stmt)
            apollo_end = a0 + len(apollo_window(stmt))
            o0 = a0 + len(r["prefix"]) + 1
            obj_span = (o0, o0 + len(r[f"obj_{which}"]))
            lines.append(f"{cell}: {show(tok, text, a0, apollo_end, obj_span)}")
        lines.append("")
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    Path(dst).write_text("\n".join(lines))
    print("\n".join(lines[:12]))


if __name__ == "__main__":
    main(*sys.argv[1:])
