"""EXPLORATORY. The A/B/C decomposition of run_2x2.py, repeated for other pools.

Motivation: in the stmt pool, T and F differ only at the object token(s) and the final '.',
because earlier statement tokens are identical (causal attention), so B and C are diluted
by ~1/n_statement_tokens while A is present at every token. 'last' and 'obj' have no dilution.

Usage: python -I scripts/decomp_pools.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from probes import ROOT, load  # noqa: E402
from run_2x2 import CELLS, COMB, LAYER, N_PERM, N_SPLIT, signed_sqrt, split_half  # noqa: E402


def main():
    facts = pd.read_csv(ROOT / "data/facts.csv")
    tr = np.where(facts.split == "train")[0]
    rng = np.random.default_rng(0)
    out = {}
    for model, L in LAYER.items():
        out[model] = {}
        for pool in ["stmt", "obj", "last"]:
            X = {c: load(model, "cells", c, pool, L) for c in CELLS}
            allt = np.concatenate([X[c][tr] for c in CELLS])
            mu, sd = allt.mean(0), allt.std(0) + 1e-6
            S = {c: (X[c] - mu) / sd for c in CELLS}
            names, G = split_half(S, COMB, rng, N_SPLIT)
            nsq = dict(zip(names, np.diag(G)))
            r = {f"|{n}|": round(signed_sqrt(nsq[n]), 3) for n in names}
            r["cos(A,B)"] = round(float(G[0, 1] / np.sqrt(abs(nsq["A"] * nsq["B"]))), 3)
            stack = np.stack([S[c] for c in CELLS], 1)
            N = len(stack)
            null = {n: [] for n in names}
            for _ in range(N_PERM):
                P = np.argsort(rng.random((N, 4)), 1)
                perm = stack[np.arange(N)[:, None], P]
                _, Gp = split_half({c: perm[:, k] for k, c in enumerate(CELLS)}, COMB, rng, 1)
                for k, n in enumerate(names):
                    null[n].append(signed_sqrt(Gp[k, k]))
            for n in names:
                r[f"null95 |{n}|"] = round(float(np.percentile(null[n], 95)), 3)
            r["|B|/|A|"] = round(r["|B|"] / r["|A|"], 3)
            r["|C|/min(|A|,|B|)"] = round(r["|C|"] / min(r["|A|"], r["|B|"]), 3)
            out[model][pool] = r
            print(model, pool, r, flush=True)
    (ROOT / "results" / "decomp_pools.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
