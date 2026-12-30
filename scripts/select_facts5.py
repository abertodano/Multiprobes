"""Keep the facts that every listed model knows in 4-bit (same bar as select_facts.py); splits are unchanged.
Also drops two facts whose "false" object is a true answer (religion of X: Islam vs "Muslim").

Usage: python -I scripts/select_facts5.py [models ...]   -> data/facts5.csv, data/knowledge/margins_4bit.csv
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MARGIN, MIN_LP = 2.0, -2.0
BAD = {9838: "Shah Jahan", 13236: "Emirate of Granada"}


def main(*models):
    f = pd.read_csv(ROOT / "data/facts.csv")
    assert f[f.case_id.isin(BAD)].obj_false.eq("Muslim").all()
    ok, out = ~f.case_id.isin(BAD), f[["case_id", "split"]].copy()
    for m in models:
        i = pd.read_csv(ROOT / f"activations/{m}-4bit/known/index.csv").pivot(index="row", columns="cell")
        out[f"margin_{m}"] = i.lp_obj.neutralT - i.lp_obj.neutralF
        out[f"lp_true_{m}"] = i.lp_obj.neutralT / i.n_obj.neutralT
        k = (out[f"margin_{m}"] > MARGIN) & (out[f"lp_true_{m}"] > MIN_LP)
        print(f"{m}: knows {k.sum()} of {len(f)}")
        ok &= k
    out.to_csv(ROOT / "data/knowledge/margins_4bit.csv", index=False, float_format="%.3f")
    f[ok].to_csv(ROOT / "data/facts5.csv", index=False)
    print(f"kept {ok.sum()}:", f[ok].split.value_counts().to_dict())


if __name__ == "__main__":
    main(*(sys.argv[1:] or ["Qwen3-0.6B", "Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B", "Qwen3-14B"]))
