"""Preregistered 2x2 analysis (see PREREG.md). One model per call, at its fixed 28%-depth layer.

Outputs in results/<model>/:
  transfer_<pool>.csv     6x6 test AUROC (rows = probe trained on pair, cols = evaluated pair), LR and DoM
  transfer_ci_stmt.csv    paired-bootstrap 95% CIs for the headline (stmt, LR) matrix
  decomposition.json      split-half |A|,|B|,|C|, cosines, permutation null, probe-vs-A/B cosines
  controls.json           H1 Apollo-probe transfer, H6 paraphrase floor, H7 new-wording transfer
  chosen_C.json           C picked on val for each probe

Usage: python -I scripts/run_2x2.py Qwen3-0.6B
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).parent))
from probes import PAIRS, ROOT, Probe, load  # noqa: E402

LAYER = {"Qwen3-0.6B": 8, "Qwen3-1.7B": 8, "Qwen3-4B": 10}  # 28% depth, frozen in PREREG.md
CGRID = [0.001, 0.01, 0.1, 1.0]
POOLS = ["stmt", "obj", "last", "pre"]
CELLS = ["hT", "hF", "dT", "dF"]
N_BOOT, N_SPLIT, N_PERM = 1000, 100, 1000


def auc(s0, s1):
    r = rankdata(np.r_[s0, s1])
    n0, n1 = len(s0), len(s1)
    return (r[n0:].sum() - n1 * (n1 + 1) / 2) / (n0 * n1)


def boot_ci(s0, s1, rng):
    k = len(s0)
    v = [auc(s0[i], s1[i]) for i in (rng.integers(0, k, k) for _ in range(N_BOOT))]
    return np.percentile(v, [2.5, 97.5])


def fit_pair(X, tr, va, a, b, kind):
    """Fit probe a->b; for LR pick C on val (ties -> smaller C, i.e. more regularised)."""
    if kind == "dom":
        return Probe("dom").fit(X[a][tr], X[b][tr]), None
    best = None
    for C in CGRID:
        p = Probe("lr", C).fit(X[a][tr], X[b][tr])
        v = auc(p.score(X[a][va]), p.score(X[b][va]))
        if best is None or v > best[0] + 0.002:
            best = (v, C, p)
    return best[2], best[1]


def split_half(S, comb, rng, n_split):
    """S: dict cell -> [N, d]. comb: dict name -> dict cell -> coefficient.
    Returns split-half estimates of <X,Y> for all name pairs, averaged over splits."""
    N = next(iter(S.values())).shape[0]
    names = list(comb)
    acc = np.zeros((len(names), len(names)))
    for _ in range(n_split):
        perm = rng.permutation(N)
        h1, h2 = perm[: N // 2], perm[N // 2 : 2 * (N // 2)]
        V1 = np.stack([sum(c * S[k][h1].mean(0) for k, c in comb[n].items()) for n in names])
        V2 = np.stack([sum(c * S[k][h2].mean(0) for k, c in comb[n].items()) for n in names])
        G = V1 @ V2.T
        acc += (G + G.T) / 2
    return names, acc / n_split


def signed_sqrt(x):
    return float(np.sign(x) * np.sqrt(abs(x)))


COMB = {
    "A": {"dT": 0.5, "dF": 0.5, "hT": -0.5, "hF": -0.5},
    "B": {"hF": 0.5, "dF": 0.5, "hT": -0.5, "dT": -0.5},
    "C": {"dF": 1, "dT": -1, "hF": -1, "hT": 1},
}


def main(model):
    t0 = time.time()
    L = LAYER[model]
    facts = pd.read_csv(ROOT / "data/facts.csv")
    tr, va, te = (np.where(facts.split == s)[0] for s in ["train", "val", "test"])
    od = ROOT / "results" / model
    od.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    chosen_C, controls, decomp = {}, {}, {}

    for pool in POOLS:
        X = {c: load(model, "cells", c, pool, L) for c in CELLS}
        rows = []
        for kind in ["lr", "dom"]:
            for pname, (a, b) in PAIRS.items():
                p, C = fit_pair(X, tr, va, a, b, kind)
                if C is not None:
                    chosen_C[f"{pool}/{pname}"] = C
                for ename, (ea, eb) in PAIRS.items():
                    s0, s1 = p.score(X[ea][te]), p.score(X[eb][te])
                    row = dict(kind=kind, train=pname, eval=ename, auroc=auc(s0, s1))
                    if pool == "stmt" and kind == "lr":
                        row["lo"], row["hi"] = boot_ci(s0, s1, rng)
                    rows.append(row)
                if pool == "stmt" and kind == "lr":
                    decomp.setdefault("_probes", {})[pname] = p
        df = pd.DataFrame(rows)
        df.to_csv(od / f"transfer_{pool}.csv", index=False)
        if pool == "stmt":
            df[df.kind == "lr"].to_csv(od / "transfer_ci_stmt.csv", index=False)
        print(f"\n[{model} L{L} pool={pool}] LR 6x6 test AUROC (row=trained on, col=evaluated on)")
        print(df[df.kind == "lr"].pivot(index="train", columns="eval", values="auroc")
              .loc[list(PAIRS), list(PAIRS)].round(3).to_string())
        print(f"  ({time.time() - t0:.0f}s)", flush=True)

    # ---- decomposition (stmt pool, all facts, standardised with train stats of all 4 cells)
    X = {c: load(model, "cells", c, "stmt", L) for c in CELLS}
    mu = np.concatenate([X[c][tr] for c in CELLS]).mean(0)
    sd = np.concatenate([X[c][tr] for c in CELLS]).std(0) + 1e-6
    S = {c: (X[c] - mu) / sd for c in CELLS}
    names, G = split_half(S, COMB, rng, N_SPLIT)
    nsq = dict(zip(names, np.diag(G)))
    out = {f"|{n}|": signed_sqrt(nsq[n]) for n in names}
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if i < j:
                out[f"cos({a},{b})"] = float(G[i, j] / np.sqrt(abs(nsq[a] * nsq[b])))
    # permutation null: shuffle the 4 cell labels within each fact, one split each
    stack = np.stack([S[c] for c in CELLS], 1)  # [N, 4, d]
    null = {n: [] for n in names}
    N = stack.shape[0]
    for _ in range(N_PERM):
        P = np.argsort(rng.random((N, 4)), 1)
        perm = stack[np.arange(N)[:, None], P]
        Sp = {c: perm[:, k] for k, c in enumerate(CELLS)}
        _, Gp = split_half(Sp, COMB, rng, 1)
        for k, n in enumerate(names):
            null[n].append(signed_sqrt(Gp[k, k]))
    for n in names:
        out[f"null95 |{n}|"] = float(np.percentile(null[n], 95))
    # cosine of each LR probe direction (in the probe's own standardised space) with A and B,
    # using held-out facts for the numerator so the probe's training noise doesn't leak in
    ho = np.r_[va, te]
    for pname, p in decomp.pop("_probes").items():
        for n in ["A", "B"]:
            v = sum(c * ((X[k][ho] - p.mu) / p.sd).mean(0) for k, c in COMB[n].items())
            # norm of the contrast in this probe's standardisation, split-half on held-out facts
            Sh = {k: (X[k][ho] - p.mu) / p.sd for k in CELLS}
            _, g = split_half(Sh, {n: COMB[n]}, rng, 20)
            out[f"cos(w_{pname},{n})"] = float(p.w @ v / np.sqrt(abs(g[0, 0])))
    out["ratio |B|/|A|"] = out["|B|"] / out["|A|"]
    out["H4 claude: |C| < 0.5 min(|A|,|B|)"] = bool(out["|C|"] < 0.5 * min(out["|A|"], out["|B|"]))
    (od / "decomposition.json").write_text(json.dumps(out, indent=1))
    print(f"\n[{model}] decomposition (stmt, all facts, split-half):")
    for k, v in out.items():
        print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")
    print(f"  ({time.time() - t0:.0f}s)", flush=True)

    # ---- H1: Apollo replication probe (Apollo facts, pre window, C=0.1) on 2x2 test cells
    H, D = load(model, "apollo", "h", "pre", L), load(model, "apollo", "d", "pre", L)
    keep = ~np.isnan(H[:, 0])
    ap = Probe("lr", 0.1).fit(H[keep], D[keep])
    controls["H1_apollo_probe"] = {
        f"{a}->{b}": auc(ap.score(X[a][te]), ap.score(X[b][te]))
        for a, b in [("hT", "dT"), ("hF", "dF"), ("hT", "hF"), ("dT", "dF"), ("hF", "dT"), ("hT", "dF")]
    }
    # ---- H6: paraphrase floor (LR, C tuned on val) and paraphrase-direction cosines with A
    Pp = {c: load(model, "para", c, "stmt", L) for c in ["h2T", "h2F", "d2T", "d2F"]}
    allX = {**X, **Pp}
    h6 = {}
    for a, b in [("hT", "h2T"), ("hF", "h2F"), ("dT", "d2T"), ("dF", "d2F")]:
        p, _ = fit_pair(allX, tr, va, a, b, "lr")
        h6[f"{a} vs {b}"] = auc(p.score(allX[a][te]), p.score(allX[b][te]))
    Sall = {c: (allX[c] - mu) / sd for c in allX}
    comb2 = {"A": COMB["A"],
             "Ph": {"h2T": 0.5, "h2F": 0.5, "hT": -0.5, "hF": -0.5},
             "Pd": {"d2T": 0.5, "d2F": 0.5, "dT": -0.5, "dF": -0.5}}
    n2, G2 = split_half(Sall, comb2, rng, N_SPLIT)
    d2 = np.diag(G2)
    h6["cos(Ph,A)"] = float(G2[0, 1] / np.sqrt(abs(d2[0] * d2[1])))
    h6["cos(Pd,A)"] = float(G2[0, 2] / np.sqrt(abs(d2[0] * d2[2])))
    h6["|Ph|"], h6["|Pd|"] = signed_sqrt(d2[1]), signed_sqrt(d2[2])
    controls["H6_paraphrase"] = h6
    # ---- H7: instr probes trained on h vs d, evaluated on new wordings
    h7 = {}
    for pname, tf in [("instr|T", "T"), ("instr|F", "F")]:
        a, b = PAIRS[pname]
        p, _ = fit_pair(X, tr, va, a, b, "lr")
        for ea, eb in [("h2", "d2"), ("h", "d2"), ("h2", "d"), ("h", "h2"), ("d", "d2")]:
            h7[f"{pname} on {ea}{tf}->{eb}{tf}"] = auc(p.score(allX[ea + tf][te]), p.score(allX[eb + tf][te]))
    controls["H7_new_wording"] = h7
    (od / "controls.json").write_text(json.dumps(controls, indent=1))
    (od / "chosen_C.json").write_text(json.dumps(chosen_C, indent=1))
    print(f"\n[{model}] controls:")
    print(json.dumps(controls, indent=1))
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1])
