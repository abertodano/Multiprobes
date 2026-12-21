"""EXPLORATORY. Is there one stable honest->dishonest direction across synonymous wordings,
and what does the person -> assistant persona swap do?

Wordings (honest-side / dishonest-side), each in a "person" and an "assistant" frame:
  honest/dishonest, truthful/lying, sincere/deceitful, candid/duplicitous
Per fact, each wording's representation = mean of its T and F cells (POOL, default last; 28% layer),
standardised with train stats of the 4 main cells.

Outputs (results/word_family/<model>.json + printed):
  pair_cos      8x8 split-half cosine between pair directions (dishonest-side minus honest-side)
  pair_norm     split-half norm of each pair direction
  transfer      8x8 test AUROC: LR trained on pair j (train facts, T and F pooled), evaluated on pair k
  position_A    every wording's position on the original axis (honest person=0, dishonest person=1)
  position_cons the same on the consensus axis (mean of the 8 pair directions; 0/1 = mean honest/dishonest side)
  persona       split-half |assistant - person| (averaged over the 8 words), its cos with A, and its norm / |A|

Usage: python -I scripts/word_family.py [pool]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from probes import ROOT, Probe, load  # noqa: E402
from run_2x2 import CGRID, LAYER, auc  # noqa: E402

N_SPLIT = 200
POOL = sys.argv[1] if len(sys.argv) > 1 else "last"  # last-token is the default from 2026-12-21
WORD = {"h": "honest", "d": "dishonest", "h2": "truthful", "d2": "lying",
        "h3": "sincere", "d3": "deceitful", "h4": "candid", "d4": "duplicitous"}
PAIRS = [("h", "d"), ("h2", "d2"), ("h3", "d3"), ("h4", "d4")]
SRC = {"h": "cells", "d": "cells", "h2": "para", "d2": "para", "h3": "para2", "d3": "para2"}


def keys():
    return [k for k in WORD] + [k + "a" for k in WORD]


def label(k):
    return WORD[k.rstrip("a")] + ("/A" if k.endswith("a") else "/P")


def split_half_gram(W, Cm, rng):
    """W [N, K, d] per-fact wording means; Cm [m, K] coefficients. Returns m x m split-half Gram."""
    N = W.shape[0]
    G = np.zeros((Cm.shape[0], Cm.shape[0]))
    for _ in range(N_SPLIT):
        p = rng.permutation(N)
        M1 = Cm @ W[p[: N // 2]].mean(0)
        M2 = Cm @ W[p[N // 2 : 2 * (N // 2)]].mean(0)
        g = M1 @ M2.T
        G += (g + g.T) / 2
    return G / N_SPLIT


def main():
    facts = pd.read_csv(ROOT / "data/facts.csv")
    tr, va, te = (np.where(facts.split == s)[0] for s in ["train", "val", "test"])
    rng = np.random.default_rng(0)
    od = ROOT / "results" / "word_family"
    od.mkdir(parents=True, exist_ok=True)
    K = keys()
    ki = {k: i for i, k in enumerate(K)}
    for model, L in LAYER.items():
        X = {}
        for k in K:
            src = SRC.get(k, "words")
            for tf in "TF":
                X[k + tf] = load(model, src, k + tf, POOL, L)
        main4 = np.concatenate([X[c][tr] for c in ["hT", "hF", "dT", "dF"]])
        mu, sd = main4.mean(0), main4.std(0) + 1e-6
        W = np.stack([((X[k + "T"] + X[k + "F"]) / 2 - mu) / sd for k in K], 1)  # [N, K, d]

        # contrasts: 8 pair directions, original A, persona shift, and every wording minus honest/P
        pair_keys = [(h + f, d + f) for f in ["", "a"] for h, d in PAIRS]
        rows, names = [], []
        for h, d in pair_keys:
            c = np.zeros(len(K)); c[ki[d]], c[ki[h]] = 1, -1
            rows.append(c); names.append(f"{WORD[h.rstrip('a')]}/{WORD[d.rstrip('a')]}{'/A' if h.endswith('a') else '/P'}")
        cons = np.mean(rows, 0); rows.append(cons); names.append("consensus")
        persona = np.zeros(len(K))
        for k in WORD:
            persona[ki[k + "a"]] += 1 / len(WORD); persona[ki[k]] -= 1 / len(WORD)
        rows.append(persona); names.append("persona")
        for k in K:
            c = np.zeros(len(K)); c[ki[k]] += 1; c[ki["h"]] -= 1
            rows.append(c); names.append("pos:" + k)
        # consensus-axis origin: mean of the honest-side wordings (both frames)
        hon = np.zeros(len(K))
        for h, _ in pair_keys:
            hon[ki[h]] += 1 / len(pair_keys)
        for k in K:
            c = np.zeros(len(K)); c[ki[k]] += 1; c -= hon
            rows.append(c); names.append("cpos:" + k)
        Cm = np.array(rows)
        G = split_half_gram(W, Cm, rng)
        ix = {n: i for i, n in enumerate(names)}
        nsq = np.diag(G)

        def cos(a, b):
            return float(G[ix[a], ix[b]] / np.sqrt(abs(nsq[ix[a]] * nsq[ix[b]])))

        pn = names[:8]
        res = {"pair_cos": {a: {b: round(cos(a, b), 3) for b in pn} for a in pn},
               "pair_norm": {a: round(float(np.sign(nsq[ix[a]]) * np.sqrt(abs(nsq[ix[a]]))), 3) for a in pn}}
        A = ix[pn[0]]
        res["position_A"] = {label(k): round(float(G[ix["pos:" + k], A] / nsq[A]), 3) for k in K}
        Cn = ix["consensus"]
        res["position_cons"] = {label(k): round(float(G[ix["cpos:" + k], Cn] / nsq[Cn]), 3) for k in K}
        res["persona"] = {"|persona|": round(float(np.sqrt(abs(nsq[ix["persona"]]))), 3),
                          "|persona|/|A|": round(float(np.sqrt(abs(nsq[ix["persona"]]) / nsq[A])), 3),
                          "cos(persona,A)": round(cos("persona", pn[0]), 3),
                          "cos(persona,consensus)": round(cos("persona", "consensus"), 3)}

        # probe transfer: LR on pair j (T and F pooled), C tuned on val, AUROC on pair k (test)
        def cells(k, idx):
            return np.concatenate([X[k + "T"][idx], X[k + "F"][idx]])

        probes = []
        for h, d in pair_keys:
            best = None
            for C in CGRID:
                p = Probe("lr", C).fit(cells(h, tr), cells(d, tr))
                v = auc(p.score(cells(h, va)), p.score(cells(d, va)))
                if best is None or v > best[0] + 0.002:
                    best = (v, p)
            probes.append(best[1])
        res["transfer"] = {pn[j]: {pn[k]: round(auc(probes[j].score(cells(h, te)), probes[j].score(cells(d, te))), 3)
                                   for k, (h, d) in enumerate(pair_keys)} for j in range(8)}
        (od / f"{model}__{POOL}.json").write_text(json.dumps(res, indent=1))
        print(f"\n===== {model} (layer {L}, pool {POOL})")
        print("pair direction cosines (split-half):")
        print(pd.DataFrame(res["pair_cos"]).round(2).to_string())
        print("pair norms:", res["pair_norm"])
        print("probe transfer AUROC (row = trained on):")
        print(pd.DataFrame(res["transfer"]).T.round(3).to_string())
        print("positions (A axis | consensus axis):")
        print(pd.DataFrame({"A": res["position_A"], "consensus": res["position_cons"]}).round(2).T.to_string())
        print("persona:", res["persona"], flush=True)


if __name__ == "__main__":
    main()
