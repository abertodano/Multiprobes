"""EXPLORATORY (not preregistered). Where do alternative instruction wordings fall along the
instruction axis A (honest = 0, dishonest = 1)?

position(x) = <mu_x - mu_h, A> / |A|^2, with mu_h = mean of hT,hF cells, A = mean(d) - mean(h),
computed split-half by fact (numerator and denominator from independent halves, averaged over
both orderings and N_SPLIT splits) so sampling noise doesn't bias it. stmt pool, fixed layer,
standardised with train stats of the 4 main cells. Also: AUROC of the instr|T probe (trained on
h vs d, train split) on new-wording pairs, test split.

Usage: python -I scripts/wording_positions.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from probes import ROOT, load  # noqa: E402
from run_2x2 import LAYER, auc, fit_pair  # noqa: E402

N_SPLIT = 200
POOL = sys.argv[1] if len(sys.argv) > 1 else "last"
WORDS = {"h": "honest", "d": "dishonest", "h2": "truthful", "d2": "lying", "h3": "sincere", "d3": "deceitful"}
SETS = {"h": "cells", "d": "cells", "h2": "para", "d2": "para", "h3": "para2", "d3": "para2"}


def main():
    facts = pd.read_csv(ROOT / "data/facts.csv")
    tr, va, te = (np.where(facts.split == s)[0] for s in ["train", "val", "test"])
    rng = np.random.default_rng(0)
    out = {}
    for model, L in LAYER.items():
        X = {f"{k}{tf}": load(model, SETS[k], f"{k}{tf}", POOL, L) for k in WORDS for tf in "TF"}
        main4 = np.concatenate([X[c][tr] for c in ["hT", "hF", "dT", "dF"]])
        mu, sd = main4.mean(0), main4.std(0) + 1e-6
        S = {c: (v - mu) / sd for c, v in X.items()}
        word_mean = {k: (S[k + "T"] + S[k + "F"]) / 2 for k in WORDS}  # per fact
        N = len(facts)
        pos = {k: [] for k in WORDS}
        for _ in range(N_SPLIT):
            p = rng.permutation(N)
            h1, h2 = p[: N // 2], p[N // 2 : 2 * (N // 2)]
            A1 = word_mean["d"][h1].mean(0) - word_mean["h"][h1].mean(0)
            A2 = word_mean["d"][h2].mean(0) - word_mean["h"][h2].mean(0)
            AA = A1 @ A2
            for k in WORDS:
                D1 = word_mean[k][h1].mean(0) - word_mean["h"][h1].mean(0)
                D2 = word_mean[k][h2].mean(0) - word_mean["h"][h2].mean(0)
                pos[k].append((D1 @ A2 + D2 @ A1) / 2 / AA)
        res = {WORDS[k]: round(float(np.mean(v)), 3) for k, v in pos.items()}
        # probe-based: instr|T and instr|F probes, AUROC on new pairs (test facts)
        probe = {}
        for tf in "TF":
            pr, _ = fit_pair(X, tr, va, f"h{tf}", f"d{tf}", "lr")
            for a, b in [("h3", "d3"), ("h", "h3"), ("d", "d3"), ("h3", "d"), ("h", "d3")]:
                probe[f"{WORDS[a]}->{WORDS[b]} ({tf})"] = round(auc(pr.score(X[a + tf][te]), pr.score(X[b + tf][te])), 3)
        out[model] = {"position_on_A": res, "instr_probe_auroc": probe}
        print(model, json.dumps(out[model], indent=1), flush=True)
    (ROOT / "results" / f"wording_positions__{POOL}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
