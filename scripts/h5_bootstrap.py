"""CI for H5: split-half |B|/|A| per model, plus paired differences across model sizes.

Bootstrap over facts with the SAME resample for all models (facts are shared -> paired).
Inside each resample, split-half is done over UNIQUE facts, so a fact drawn twice lands in one
half only (otherwise duplicates would correlate the halves and reintroduce the noise bias).
stmt pool, fixed 28% layer, standardised with train stats of the 4 cells (as run_2x2.py).

Usage: python -I scripts/h5_bootstrap.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from probes import ROOT, load  # noqa: E402
from run_2x2 import LAYER  # noqa: E402

N_BOOT, N_SPLIT = 1000, 10


def per_fact_contrasts(model):
    facts = pd.read_csv(ROOT / "data/facts.csv")
    tr = np.where(facts.split == "train")[0]
    X = {c: load(model, "cells", c, "stmt", LAYER[model]) for c in ["hT", "hF", "dT", "dF"]}
    allt = np.concatenate([X[c][tr] for c in X])
    mu, sd = allt.mean(0), allt.std(0) + 1e-6
    S = {c: (v - mu) / sd for c, v in X.items()}
    a = 0.5 * (S["dT"] + S["dF"] - S["hT"] - S["hF"])
    b = 0.5 * (S["hF"] + S["dF"] - S["hT"] - S["dT"])
    return np.stack([a, b], 1)  # [N, 2, d]


def ratio(V, counts, rng, n_split):
    """V [N,2,d]; counts [N] = multiplicity of each fact in the resample (0 = not drawn)."""
    drawn = np.where(counts > 0)[0]
    W = np.zeros((2 * n_split, len(V)))
    for s in range(n_split):
        half = rng.random(len(drawn)) < 0.5
        W[2 * s, drawn[half]] = counts[drawn[half]]
        W[2 * s + 1, drawn[~half]] = counts[drawn[~half]]
    W /= W.sum(1, keepdims=True)
    M = np.einsum("sn,nkd->skd", W, V)  # half-means [2*n_split, 2, d]
    dots = np.einsum("skd,skd->k", M[0::2], M[1::2]) / n_split  # split-half |A|^2, |B|^2
    return np.sqrt(max(dots[1], 0)) / np.sqrt(dots[0])


def main():
    models = list(LAYER)
    V = {m: per_fact_contrasts(m) for m in models}
    N = len(next(iter(V.values())))
    rng = np.random.default_rng(0)
    point = {m: ratio(V[m], np.ones(N, int), rng, 100) for m in models}
    boots = {m: [] for m in models}
    for _ in range(N_BOOT):
        counts = np.bincount(rng.integers(0, N, N), minlength=N)
        for m in models:
            boots[m].append(ratio(V[m], counts, rng, N_SPLIT))
    boots = {m: np.array(v) for m, v in boots.items()}
    out = {"ratio": {m: dict(point=round(point[m], 4), ci95=np.percentile(boots[m], [2.5, 97.5]).round(4).tolist())
                     for m in models}, "diff": {}}
    for i, a in enumerate(models):
        for b in models[i + 1:]:
            d = boots[b] - boots[a]
            out["diff"][f"{b} - {a}"] = dict(point=round(point[b] - point[a], 4),
                                            ci95=np.percentile(d, [2.5, 97.5]).round(4).tolist(),
                                            p_le_0=round(float((d <= 0).mean()), 4))
    (ROOT / "results" / "h5_bootstrap.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
