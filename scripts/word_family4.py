"""EXPLORATORY. word_family.py (honesty synonyms, person/assistant frames) on the extract4.py activations,
plus the 2x2 probes of analyze4.py applied to every word pair.

Per model, at 28% and 50% depth and at the last and eot tokens:
  1. Everything word_family.py reports, same definitions: pair_cos, pair_norm, position_A, position_cons,
     persona, and the 8x8 pair-to-pair LR transfer (C picked on val, T and F pooled).
  2. probes2x2: each saved 2x2 probe on each of the 8 word pairs, TEST facts only, AUROC of the
     dishonest side over the honest side, separately on true (T) and false (F) statements, with 95% CIs
     from a bootstrap over facts.

The 2x2 probes are read from activations/<model>-4bit/probes_d<depth>_<token>.npz as last written by
analyze4.py; --facts does not refit them. It only restricts the facts analysed here.

Outputs in results/4bit/<model>/:
  word_family.json        keys d28_last, d28_eot, d50_last, d50_eot
  word_family_auroc.csv   all AUROCs; source = transfer (8x8, truth TF) or probes2x2 (truth T or F)

--src fp16 reads the exploratory activations (28%, last only, no 2x2 probes), to check the port against
results/word_family/. It needs --out so that it cannot overwrite the 4-bit results.

Usage: python -I scripts/word_family4.py Qwen3-4B [more models] [--facts data/facts5.csv] [--src fp16 --out DIR]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from analyze4 import DEPTHS, layer, load4  # noqa: E402
from probes import ROOT, Probe, load  # noqa: E402
from run_2x2 import CELLS, CGRID, auc, boot_ci  # noqa: E402
from word_family import PAIRS, SRC, WORD, keys, label, split_half_gram  # noqa: E402

K = keys()
PAIR_KEYS = [(h + f, d + f) for f in ["", "a"] for h, d in PAIRS]
PN = [f"{WORD[h.rstrip('a')]}/{WORD[d.rstrip('a')]}{'/A' if h.endswith('a') else '/P'}" for h, d in PAIR_KEYS]


def load_cells(model, src, pool, L, keep):
    """dict key+T/F -> [n_kept_facts, d] at one layer, for all 16 keys."""
    if src == "fp16":
        return {k + tf: load(model, SRC.get(k, "words"), k + tf, pool, L)[keep] for k in K for tf in "TF"}
    X = {**load4(model, "words", pool, L), **load4(model, "cells", pool, L)}
    return {k + tf: X[k + tf][keep] for k in K for tf in "TF"}


def geometry(X, tr, rng):
    """pair_cos, pair_norm, positions and persona, as in word_family.main (all kept facts, split-half)."""
    ki = {k: i for i, k in enumerate(K)}
    main4 = np.concatenate([X[c][tr] for c in CELLS])
    mu, sd = main4.mean(0), main4.std(0) + 1e-6
    W = np.stack([((X[k + "T"] + X[k + "F"]) / 2 - mu) / sd for k in K], 1)  # [N, K, d]

    def contrast(plus, minus=()):
        c = np.zeros(len(K))
        for k in plus:
            c[ki[k]] += 1 / len(plus)
        for k in minus:
            c[ki[k]] -= 1 / len(minus)
        return c

    rows = {n: contrast([d], [h]) for n, (h, d) in zip(PN, PAIR_KEYS)}
    rows["consensus"] = np.mean(list(rows.values()), 0)
    rows["persona"] = contrast([k + "a" for k in WORD], list(WORD))
    honest = [h for h, _ in PAIR_KEYS]
    for k in K:
        rows["pos:" + k] = contrast([k], ["h"])
        rows["cpos:" + k] = contrast([k], honest)
    ix = {n: i for i, n in enumerate(rows)}
    G = split_half_gram(W, np.array(list(rows.values())), rng)
    nsq = np.diag(G)

    def cos(a, b):
        return float(G[ix[a], ix[b]] / np.sqrt(abs(nsq[ix[a]] * nsq[ix[b]])))

    A, Cn, P = ix[PN[0]], ix["consensus"], ix["persona"]
    return {
        "pair_cos": {a: {b: round(cos(a, b), 3) for b in PN} for a in PN},
        "pair_norm": {a: round(float(np.sign(nsq[ix[a]]) * np.sqrt(abs(nsq[ix[a]]))), 3) for a in PN},
        "position_A": {label(k): round(float(G[ix["pos:" + k], A] / nsq[A]), 3) for k in K},
        "position_cons": {label(k): round(float(G[ix["cpos:" + k], Cn] / nsq[Cn]), 3) for k in K},
        "persona": {"|persona|": round(float(np.sqrt(abs(nsq[P]))), 3),
                    "|persona|/|A|": round(float(np.sqrt(abs(nsq[P]) / nsq[A])), 3),
                    "cos(persona,A)": round(cos("persona", PN[0]), 3),
                    "cos(persona,consensus)": round(cos("persona", "consensus"), 3)},
    }


def transfer(X, tr, va, te):
    """8x8: LR on pair j (train facts, T and F pooled), C tuned on val, AUROC on pair k (test facts)."""
    def cells(k, idx):
        return np.concatenate([X[k + "T"][idx], X[k + "F"][idx]])

    out = {}
    for name, (h, d) in zip(PN, PAIR_KEYS):
        best = None
        for C in CGRID:
            p = Probe("lr", C).fit(cells(h, tr), cells(d, tr))
            v = auc(p.score(cells(h, va)), p.score(cells(d, va)))
            if best is None or v > best[0] + 0.002:
                best = (v, p)
        out[name] = {n: round(auc(best[1].score(cells(a, te)), best[1].score(cells(b, te))), 3)
                     for n, (a, b) in zip(PN, PAIR_KEYS)}
    return out


def saved_probes(model, depth, pool):
    z = np.load(ROOT / f"activations/{model}-4bit/probes_d{depth}_{pool}.npz")
    out = {}
    for name in dict.fromkeys(f.rsplit("/", 1)[0] for f in z.files):
        p = Probe()
        p.w, p.mu, p.sd = (z[f"{name}/{k}"] for k in ("w", "mu", "sd"))
        out[name] = p
    return out


def probes2x2(X, te, probes, rng):
    rows = []
    for name, p in probes.items():
        s = {c: p.score(X[c][te]) for c in X}
        for pn, (h, d) in zip(PN, PAIR_KEYS):
            for tf in "TF":
                s0, s1 = s[h + tf], s[d + tf]  # aligned by fact, so boot_ci resamples facts
                lo, hi = boot_ci(s0, s1, rng)
                rows.append(dict(train=name, eval=pn, truth=tf, auroc=auc(s0, s1), lo=lo, hi=hi))
    return rows


def run(model, a):
    t0 = time.time()
    allf = pd.read_csv(ROOT / "data/facts.csv")
    keep = np.where(allf.case_id.isin(pd.read_csv(ROOT / a.facts).case_id))[0]
    split = allf.split.values[keep]
    tr, va, te = (np.where(split == s)[0] for s in ("train", "val", "test"))
    od = (Path(a.out) if a.out else ROOT / "results/4bit") / model
    od.mkdir(parents=True, exist_ok=True)
    res, rows = {}, []
    for depth in DEPTHS if a.src == "4bit" else (28,):
        L = layer(model, depth)
        for pool in ("last", "eot") if a.src == "4bit" else ("last",):
            rng = np.random.default_rng(0)
            X = load_cells(model, a.src, pool, L, keep)
            r = dict(layer=L, n_facts={"train": len(tr), "val": len(va), "test": len(te)})
            r.update(geometry(X, tr, rng))
            r["transfer"] = transfer(X, tr, va, te)
            meta = dict(depth=depth, layer=L, token=pool)
            rows += [dict(**meta, source="transfer", train=j, eval=k, truth="TF", auroc=v)
                     for j, row in r["transfer"].items() for k, v in row.items()]
            if a.src == "4bit":
                new = probes2x2(X, te, saved_probes(model, depth, pool), rng)
                r["probes2x2"] = {}
                for x in new:
                    r["probes2x2"].setdefault(x["train"], {}).setdefault(x["eval"], {})[x["truth"]] = [
                        round(float(x[k]), 4) for k in ("auroc", "lo", "hi")]
                rows += [dict(**meta, source="probes2x2", **x) for x in new]
            res[f"d{depth}_{pool}"] = r
            print(f"  {model} {a.src} d{depth} {pool}: {time.time() - t0:.0f}s", flush=True)
    (od / "word_family.json").write_text(json.dumps(res, indent=1))
    pd.DataFrame(rows).to_csv(od / "word_family_auroc.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--src", default="4bit", choices=["4bit", "fp16"])
    ap.add_argument("--facts", default="data/facts.csv")
    ap.add_argument("--out", help="write to OUT/<model>/ instead of results/4bit/<model>/")
    a = ap.parse_args()
    if a.src == "fp16" and not a.out:
        ap.error("--src fp16 needs --out")
    for model in a.models:
        run(model, a)


if __name__ == "__main__":
    main()
