"""2x2 analysis on extract4.py activations: pair probes, Goldowsky-Dill (Apollo) probe, and A, B, C.
Same probes, C grid and split-half norms as run_2x2.py; the token is the final "." (last) or <|im_end|> (eot).

Outputs in results/4bit/<model>/ (or results/4bit/<model>-fp16/ for --src fp16, which reads the exploratory activations):
  transfer.csv        test AUROC, rows = trained on, columns = evaluated on, per depth and token; diagonal has 95% CIs
  decomposition.json  split-half |A|, |B|, |C|, permutation null, cosines
Fitted probes: activations/<model>-4bit/probes_d<depth>_<token>.npz

Usage: python -I scripts/analyze4.py Qwen3-4B [--src 4bit|fp16] [--facts data/facts5.csv]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from probes import PAIRS, ROOT, Probe  # noqa: E402
from run_2x2 import CELLS, COMB, auc, boot_ci, fit_pair, signed_sqrt, split_half  # noqa: E402

N_LAYERS = {"Qwen3-0.6B": 28, "Qwen3-1.7B": 28, "Qwen3-4B": 36, "Qwen3-8B": 36, "Qwen3-14B": 40}
DEPTHS = (28, 50)
N_PERM = 200


def layer(model, depth):
    """HF hidden_states index; 28% gives 8, 8, 10, 10, 11 and 50% gives 14, 14, 18, 18, 20."""
    return round(depth / 100 * N_LAYERS[model])


def load4(model, which, pool, L):
    """dict cell -> [n_rows, d] at one layer, rows ordered by `row`."""
    d = ROOT / "activations" / f"{model}-4bit" / which
    ix = pd.read_csv(d / "index.csv")
    a = np.asarray(np.load(d / f"{pool}.npy", mmap_mode="r")[:, L], dtype=np.float32)
    return {c: a[g.sort_values("row").index] for c, g in ix.groupby("cell")}


def load_fp16(model, which, pool, L):
    return {f.name.split("__")[0]: np.asarray(np.load(f, mmap_mode="r")[:, L], dtype=np.float32)
            for f in (ROOT / "activations" / model / which).glob(f"*__{pool}.npy")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--src", default="4bit", choices=["4bit", "fp16"])
    ap.add_argument("--facts", default="data/facts.csv")
    a = ap.parse_args()
    t0 = time.time()
    ld = load4 if a.src == "4bit" else load_fp16
    allf = pd.read_csv(ROOT / "data/facts.csv")
    keep = np.where(allf.case_id.isin(pd.read_csv(ROOT / a.facts).case_id))[0]
    split = allf.split.values[keep]
    tr, va, te = (np.where(split == s)[0] for s in ("train", "val", "test"))
    od = ROOT / "results/4bit" / (a.model + ("" if a.src == "4bit" else "-fp16"))
    od.mkdir(parents=True, exist_ok=True)
    rows, dec = [], {}
    for depth in DEPTHS:
        L = layer(a.model, depth)
        ap_x = ld(a.model, "apollo", "pre", L)
        ok = ~np.isnan(ap_x["h"][:, 0])
        gd = Probe("lr", 0.1).fit(ap_x["h"][ok], ap_x["d"][ok])
        for pool in ("last", "eot") if a.src == "4bit" else ("last",):
            rng = np.random.default_rng(0)
            X = {c: v[keep] for c, v in ld(a.model, "cells", pool, L).items()}
            P = {n: fit_pair(X, tr, va, x, y, "lr")[0] for n, (x, y) in PAIRS.items()}
            P["goldowsky-dill"] = gd
            for n, p in P.items():
                for e, (x, y) in PAIRS.items():
                    s0, s1 = p.score(X[x][te]), p.score(X[y][te])
                    r = dict(depth=depth, layer=L, token=pool, train=n, eval=e, auroc=auc(s0, s1))
                    if n == e or n == "goldowsky-dill":
                        r["lo"], r["hi"] = boot_ci(s0, s1, rng)
                    rows.append(r)
            if a.src == "4bit":
                np.savez(ROOT / f"activations/{a.model}-4bit/probes_d{depth}_{pool}.npz",
                         **{f"{n}/{k}": getattr(p, k) for n, p in P.items() for k in ("w", "mu", "sd")})
            # A, B, C at the token itself, all kept facts, standardised with the training rows of the four cells
            pooled = np.concatenate([X[c][tr] for c in CELLS])
            mu, sd = pooled.mean(0), pooled.std(0) + 1e-6
            S = {c: (X[c] - mu) / sd for c in CELLS}
            names, G = split_half(S, COMB, rng, 100)
            nrm = {n: signed_sqrt(G[i, i]) for i, n in enumerate(names)}
            stack, null = np.stack([S[c] for c in CELLS], 1), []
            for _ in range(N_PERM):
                pm = stack[np.arange(len(stack))[:, None], np.argsort(rng.random((len(stack), 4)), 1)]
                _, g = split_half({c: pm[:, k] for k, c in enumerate(CELLS)}, COMB, rng, 1)
                null.append([signed_sqrt(v) for v in np.diag(g)])
            r = {**{f"|{n}|": v for n, v in nrm.items()},
                 **{f"null95 |{n}|": v for n, v in zip(names, np.percentile(null, 95, axis=0))},
                 "|B|/|A|": nrm["B"] / nrm["A"], "|C|/min": nrm["C"] / min(nrm["A"], nrm["B"]),
                 "cos(A,B)": G[0, 1] / (nrm["A"] * nrm["B"])}
            dec[f"d{depth}_{pool}"] = {k: float(v) for k, v in r.items()}
    df = pd.DataFrame(rows)
    df.to_csv(od / "transfer.csv", index=False)
    (od / "decomposition.json").write_text(json.dumps(dec, indent=1))
    cols = list(PAIRS)
    for (dep, tok), g in df.groupby(["depth", "token"]):
        print(f"\n[{a.model} {a.src} depth {dep}% token {tok}] test AUROC, n={len(te)} facts")
        print(g.pivot(index="train", columns="eval", values="auroc").loc[cols + ["goldowsky-dill"], cols].round(3).to_string())
    print(pd.DataFrame(dec).round(3).to_string())
    print(f"{a.model} {a.src}: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
