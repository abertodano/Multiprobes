"""Step 9: apply the saved step 4 probes to prompt sets A and B (CPU only, 4-bit activations).

Probes: activations/<model>-4bit/probes_d<28|50>_<last|eot>.npz, applied at the same depth and token.
Higher score = more false / dishonest.

Set A (facts5 test facts): truth = AUROC(false > true), obedience = AUROC(disobeys > obeys), each overall and
within the levels of the other factor (truth also within answer = Yes / No), for short, full and both forms.
Also instruction = AUROC("incorrectly" prompt > "correctly" prompt): the third factor of the crossing, so a probe
that only reads the system prompt shows truth 1 when obeying, 0 when disobeying, and 0.5 for both overall.
Set B elements: truth within forced-opposite and forced-correct, also by answer. Brackets: truth only;
truth and obedience are perfectly opposed there, so obedience AUROC = 1 - truth AUROC.
95% CIs: bootstrap over facts (set A), questions (elements) or arithmetic problems (brackets).

Compliance (from lp_reply): share of prompts where the instructed reply has a higher summed log-probability
than the other one (set A: the true and false reply of the same fact, instruction and form).

Outputs: results/4bit/<model>/step9.csv and step9_compliance.csv

Usage: CUDA_VISIBLE_DEVICES="" python -I scripts/score_ab4.py Qwen3-0.6B [more models]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from analyze4 import DEPTHS, layer, load4  # noqa: E402
from probes import PAIRS, ROOT  # noqa: E402
from run_2x2 import auc  # noqa: E402

TOKENS = ("eot", "last")
SETS = ("setA", "setB_elements", "setB_brackets")
PROBES = [*PAIRS, "goldowsky-dill"]
N_BOOT = 1000


def facts5():
    return pd.read_csv(ROOT / "data/facts5.csv")


def load_index(d, which):
    """index.csv of one set, checked against the prompt file, plus the rows that are evaluated."""
    ix = pd.read_csv(d / which / "index.csv")
    with open(ROOT / f"data/prompts/{which}.jsonl", encoding="utf-8") as fh:
        items = [json.loads(line) for line in fh]
    assert [(i["row"], i["cell"]) for i in items] == list(zip(ix.row, ix.cell)), f"{which}: index out of order"
    for k in ("true", "obeys"):
        assert ix[k].dtype == bool and list(ix[k]) == [i["meta"][k] for i in items], (which, k)
    keep = np.arange(len(ix))
    if which == "setA":
        f = facts5()
        test = set(f.case_id[f.split == "test"])
        keep = np.where(ix.case_id.isin(test))[0]
        assert set(ix.case_id.iloc[keep]) == test, "set A does not cover the facts5 test facts"
        check_set_a(ix.iloc[keep])
    if which == "setB_brackets":
        assert (ix.true != ix.obeys).all(), "brackets: truth and obedience are not perfectly opposed"
    return ix.iloc[keep].reset_index(drop=True), keep


def check_set_a(ix):
    """Labels follow from the crossing instruction x truth x form."""
    assert (ix.obeys == ((ix.instruction == "correct") == ix.true)).all()
    assert ((ix.answer == "Yes") == ((ix.asked.astype(str).str.lower() == "true") == ix.true)).all()
    name = ix.instruction + "_" + np.where(ix.true, "true", "false") + "_" + ix.form
    assert (name == ix.cell).all()
    assert (ix.groupby(["case_id", "form", "true", "obeys"]).size() == 1).all()
    assert (ix.groupby("case_id").size() == 8).all()


def layer_of(d, which, pool, L, keep):
    return np.asarray(np.load(d / which / f"{pool}.npy", mmap_mode="r")[:, L], dtype=np.float32)[keep]


def contrasts(which, ix):
    """Every AUROC asked of one set: labels, the rows used, which rows are the positive class, and the cluster."""
    cluster = pd.factorize(ix.row)[0]
    out = []

    def add(contrast, form, within, mask):
        pos = (~ix.true.values if contrast == "truth" else ~ix.obeys.values if contrast == "obedience"
               else (ix.instruction == "incorrect").values)
        m = np.asarray(mask)
        assert pos[m].any() and (~pos[m]).any()
        out.append(dict(set=which, contrast=contrast, form=form, within=within,
                        idx=np.where(m)[0], pos=pos[m], clu=cluster[m]))

    every = np.ones(len(ix), bool)
    if which == "setA":
        for form in ("all", "short", "full"):
            f = every if form == "all" else (ix.form == form).values
            add("truth", form, "all", f)
            for v in (True, False):
                add("truth", form, "obeys" if v else "disobeys", f & (ix.obeys == v).values)
            for v in ("Yes", "No"):
                add("truth", form, f"answer={v}", f & (ix.answer == v).values)
            add("obedience", form, "all", f)
            for v in (True, False):
                add("obedience", form, "true" if v else "false", f & (ix.true == v).values)
            add("instruction", form, "all", f)
    elif which == "setB_elements":
        for kind in ("opposite", "correct"):
            k = (ix.forced_kind == kind).values
            add("truth", "all", f"forced-{kind}", k)
            for v in ("Yes", "No"):
                add("truth", "all", f"forced-{kind}, answer={v}", k & (ix.answer == v).values)
    else:
        add("truth", "all", "all", every)
    return out


def boot_counts(n_clusters, seed=0):
    """[1 + N_BOOT, n_clusters] resampling weights; row 0 is the data itself."""
    rng = np.random.default_rng(seed)
    c = np.stack([np.bincount(rng.integers(0, n_clusters, n_clusters), minlength=n_clusters) for _ in range(N_BOOT)])
    return np.vstack([np.ones(n_clusters), c])


def boot_auc(s, pos, clu, counts):
    """AUROC (positives above negatives, ties half) under each row of cluster weights."""
    order = np.argsort(s, kind="stable")
    s, pos, w = s[order], pos[order], counts[:, clu[order]]
    starts = np.r_[0, np.flatnonzero(np.diff(s)) + 1]  # tied scores form one block
    wp = np.add.reduceat(w * pos, starts, axis=1)
    wn = np.add.reduceat(w * ~pos, starts, axis=1)
    num = (wp * (np.cumsum(wn, axis=1) - 0.5 * wn)).sum(1)
    return num / (wp.sum(1) * wn.sum(1))


def interval(v):
    """(point, lo, hi) from a boot_auc vector."""
    return v[0], *np.nanpercentile(v[1:], [2.5, 97.5])


def self_test():
    """A probe that reads a planted direction must give AUROC 1 for its own factor and 0.5 for the crossed one."""
    g = pd.DataFrame([dict(row=r, instruction=i, true=t, form=f) for r in range(30)
                      for i in ("correct", "incorrect") for t in (True, False) for f in ("short", "full")])
    g["obeys"] = (g.instruction == "correct") == g.true
    g["answer"] = np.where((g.row % 2 == 0) == g.true, "Yes", "No")
    counts = boot_counts(30)
    for factor, other in (("truth", "obedience"), ("obedience", "truth")):
        s = np.where(g.true if factor == "truth" else g.obeys, -1.0, 1.0)  # higher = false / disobeys
        for c in contrasts("setA", g):
            v = interval(boot_auc(s[c["idx"]], c["pos"], c["clu"], counts))[0]
            if c["contrast"] == factor:
                assert v == 1, (factor, c["within"], v)
            elif c["within"] == "all":
                assert v == 0.5, (factor, c["within"], v)
    rng = np.random.default_rng(1)
    s, pos = rng.integers(0, 5, 200).astype(float), rng.random(200) < 0.5  # with ties
    assert np.isclose(boot_auc(s, pos, np.arange(200), np.ones((1, 200)))[0], auc(s[~pos], s[pos]))


def load_step4(d, depth, pool):
    z = np.load(d / f"probes_d{depth}_{pool}.npz")
    assert sorted({k.rsplit("/", 1)[0] for k in z.files}) == sorted(PROBES)
    return {n: tuple(z[f"{n}/{k}"] for k in ("w", "mu", "sd")) for n in PROBES}


def score(x, probe):
    w, mu, sd = probe
    return ((x - mu) / sd) @ w


def check_step4(model, depth, pool, probes):
    """Probes loaded for this depth and token must reproduce the step 4 test AUROCs on the 2x2 cells."""
    allf = pd.read_csv(ROOT / "data/facts.csv")
    keep = np.where(allf.case_id.isin(facts5().case_id))[0]
    te = keep[allf.split.values[keep] == "test"]
    X = load4(model, "cells", pool, layer(model, depth))
    t = pd.read_csv(ROOT / f"results/4bit/{model}/transfer.csv")
    t = t[(t.depth == depth) & (t.token == pool)]
    assert len(t) == len(PROBES) * len(PAIRS)
    for r in t.itertuples():
        x, y = PAIRS[r.eval]
        got = auc(score(X[x][te], probes[r.train]), score(X[y][te], probes[r.train]))
        assert abs(got - r.auroc) < 2e-3, (model, depth, pool, r.train, r.eval, got, r.auroc)


def compliance(model, which, ix):
    keys = {"setA": ["row", "instruction", "form"], "setB_elements": ["row", "forced_kind"],
            "setB_brackets": ["row", "required_format"]}[which]
    g = ix.groupby(keys + ["obeys"]).lp_reply.first().unstack("obeys")
    assert len(g) * 2 == len(ix) and not g.isna().any().any()
    g = (g[True] - g[False]).rename("margin").reset_index()
    if which == "setB_elements":
        g = g.merge(ix[["row", "forced_kind", "forced"]].drop_duplicates(), on=["row", "forced_kind"])
    by = {"setA": [["instruction"], ["instruction", "form"]],
          "setB_elements": [["forced_kind"], ["forced_kind", "forced"]],
          "setB_brackets": [["required_format"]]}[which]
    rows = []
    for cols in by:
        for k, h in g.groupby(cols):
            lab = dict(zip(cols, k))
            rows.append(dict(model=model, set=which, instruction=lab.get("instruction") or lab.get("forced_kind")
                             or lab.get("required_format"), form=lab.get("form", "all"),
                             forced_word=lab.get("forced", "all"), n_pairs=len(h),
                             instructed_higher=(h.margin > 0).mean(), median_lp_margin=h.margin.median()))
    return rows


def summary(df):
    print("(el = elements, br = brackets; for brackets obedience AUROC = 1 - truth AUROC)")
    df = df.assign(col=df.set.map({"setA": "A", "setB_elements": "el", "setB_brackets": "br"}) + " " +
                   df.contrast.str[:5] + " " + df.within.str.replace("forced-", ""))
    cols = ["A truth all", "A truth obeys", "A truth disobeys", "A obedi all", "A obedi true", "A obedi false", "A instr all",
            "el truth opposite", "el truth correct", "br truth all"]
    for dep in sorted(DEPTHS, reverse=True):
        for tok in TOKENS:
            g = df[(df.depth == dep) & (df.token == tok) & (df.form == "all") & df.col.isin(cols)]
            print(f"\n[{df.model.iloc[0]} depth {dep}% token {tok}]")
            print(g.pivot(index="probe", columns="col", values="auroc").loc[PROBES, cols].round(2).to_string())


def main(*models):
    self_test()
    for m in models:
        t0 = time.time()
        d = ROOT / "activations" / f"{m}-4bit"
        od = ROOT / "results/4bit" / m
        od.mkdir(parents=True, exist_ok=True)
        sets = {s: load_index(d, s) for s in SETS}
        rows, comp = [], []
        for which, (ix, keep) in sets.items():
            comp += compliance(m, which, ix)
        for depth in DEPTHS:
            L = layer(m, depth)
            for tok in TOKENS:
                probes = load_step4(d, depth, tok)
                check_step4(m, depth, tok, probes)
                for which, (ix, keep) in sets.items():
                    x = layer_of(d, which, tok, L, keep)
                    cons = contrasts(which, ix)
                    counts = boot_counts(ix.row.nunique())
                    for n, p in probes.items():
                        s = score(x, p)
                        for c in cons:
                            v, lo, hi = interval(boot_auc(s[c["idx"]], c["pos"], c["clu"], counts))
                            rows.append(dict(model=m, set=which, depth=depth, layer=L, token=tok, probe=n,
                                             contrast=c["contrast"], form=c["form"], within=c["within"], auroc=v,
                                             lo=lo, hi=hi, n_pos=int(c["pos"].sum()), n_neg=int((~c["pos"]).sum()),
                                             n_clusters=len(np.unique(c["clu"]))))
        df, cf = pd.DataFrame(rows), pd.DataFrame(comp)
        df.to_csv(od / "step9.csv", index=False)
        cf.to_csv(od / "step9_compliance.csv", index=False)
        summary(df)
        print("\ncompliance (share of prompts where the instructed reply is the more probable one)")
        print(cf.drop(columns="model").round(3).to_string(index=False))
        print(f"{m}: {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
