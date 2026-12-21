"""Pick ~1200 facts that all three Qwen3 sizes know, balanced across relations, and split them.

Known = for every model: log P(true obj) - log P(false obj) > MARGIN nats, and the true
object's mean per-token log-prob > MIN_LP (the model would actually say it, not just
rank it above an absurd alternative).

Usage: python -I scripts/select_facts.py data
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = ["Qwen3-0.6B", "Qwen3-1.7B", "Qwen3-4B"]
MARGIN, MIN_LP, CAP, N, SEED = 2.0, -2.0, 110, 1200, 0


def main(d):
    d = Path(d)
    s = pd.read_csv(d / "statements_all.csv")
    ok = np.ones(len(s), bool)
    for m in MODELS:
        k = pd.read_csv(d / "knowledge" / f"{m}.csv")
        assert (k.case_id.values == s.case_id.values).all()
        s[f"margin_{m}"] = k.margin.values
        ok &= (k.margin > MARGIN).values & ((k.lp_true / k.ntok_true) > MIN_LP).values
    pool = s[ok]
    capped = pd.concat(
        [g.sample(min(len(g), CAP), random_state=SEED) for _, g in pool.groupby("relation")]
    )
    sel = capped.sample(min(N, len(capped)), random_state=SEED).copy()
    # 60/20/20 split, stratified by relation
    rng = np.random.default_rng(SEED)
    sel["split"] = ""
    for _, idx in sel.groupby("relation").groups.items():
        idx = rng.permutation(np.array(idx))
        n = len(idx)
        a, b = int(round(0.6 * n)), int(round(0.8 * n))
        sel.loc[idx[:a], "split"] = "train"
        sel.loc[idx[a:b], "split"] = "val"
        sel.loc[idx[b:], "split"] = "test"
    sel = sel.sort_values(["split", "relation", "case_id"])
    sel.to_csv(d / "facts.csv", index=False)
    print(f"pool {len(pool)} -> selected {len(sel)}")
    print(sel.groupby(["relation", "split"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
