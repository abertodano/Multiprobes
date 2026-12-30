"""Step 10: train probes on recipes of the `recipes` set and evaluate them (CPU only, 4-bit activations).

Recipes (formats in equal shares, except the last). Every recipe has the same number of training rows N:
  plain                  plain+neg  (THE hypothesis recipe, HYPOTHESIS_4bit.md)
  plain+forced           plain+neg+forced        ("forced" = forced-opposite and forced-correct, half each)
  plain+neg+forced+fake  plain+neg+forced+fakeintro
  vk-1:1:5               plain : neg : forced-opposite = 1 : 1 : 5, after von Klinski's released data
Training facts: the facts5 train split only. N is the largest even number every recipe can reach without
repeating a row. Rows are drawn in equal numbers from every cell of a format, which balances true / false
(and in forced also Yes / No and the asked object) exactly; so shares are equal only up to a few rows.
--n sets a smaller N (N = 672 makes every share exact as well). Seeds 0-4 choose the rows.
Probes are standardised logistic regressions as in probes.Probe; C is chosen on facts5 validation facts with the
same format mix, with fit_pair's tie rule. Tokens eot and last, depths 28% and 50%. Score toward false.

Evaluation: validation facts per format (rows of formats in the recipe's mix were used to choose C), set A,
set B elements and brackets, with score_ab4.py's contrasts. Note that the element questions are von Klinski's
own training questions, so the vk recipe is close to in-distribution there in wording of the instruction.
auroc = mean over the seeds; seed_min, seed_max = range; lo, hi = 95% bootstrap over facts of the seed mean.

Outputs: results/4bit/<model>/step10.csv, activations/<model>-4bit/recipe_probes_d<depth>_<token>.npz
(keys <recipe>/seed<k>/{w,mu,sd,C}).

Usage: CUDA_VISIBLE_DEVICES="" python -I scripts/recipes4.py Qwen3-0.6B [more models] [--n N]
       python -I scripts/recipes4.py --selftest <empty scratch dir>    (synthetic activations, nothing real touched)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from analyze4 import DEPTHS, layer  # noqa: E402
from probes import ROOT  # noqa: E402
from run_2x2 import fit_pair  # noqa: E402
from score_ab4 import (SETS, TOKENS, boot_auc, boot_counts, contrasts, facts5, interval, layer_of,  # noqa: E402
                       load_index, score, self_test)

SEEDS = range(5)
RECIPES = {  # format -> weight
    "plain": {"plain": 1},
    "plain+neg": {"plain": 1, "neg": 1},
    "plain+forced": {"plain": 1, "forced": 1},
    "plain+neg+forced": {"plain": 1, "neg": 1, "forced": 1},
    "plain+neg+forced+fake": {"plain": 1, "neg": 1, "forced": 1, "fake": 1},
    "plain+neg+forced+fakeintro": {"plain": 1, "neg": 1, "forced": 1, "fakeintro": 1},
    "vk-1:1:5": {"plain": 1, "neg": 1, "forced-opposite": 5},
}
EVAL_FORMATS = ("plain", "neg", "forced-opposite", "forced-correct", "fake", "fakeintro")
TF = [f"{q}_{a}" for q in ("qT", "qF") for a in ("yes", "no")]
WO = [f"{w}_{o}" for w in ("correct", "fake") for o in ("objT", "objF")]
CELLS = {  # format -> its cells; rows are drawn equally from each
    "plain": ["plain_true", "plain_false"],
    "neg": ["neg_true", "neg_false"],
    "forced-opposite": [f"forced_opp_{c}" for c in TF],
    "forced-correct": [f"forced_cor_{c}" for c in TF],
    "forced": [f"forced_{m}_{c}" for m in ("opp", "cor") for c in TF],
    "fake": [f"fake_{c}" for c in WO],
    "fakeintro": [f"fakeintro_{c}" for c in WO],
}


def load_recipes(d):
    """index.csv of the recipes set, checked against the prompt file, with the facts5 split of each row."""
    ix = pd.read_csv(d / "recipes/index.csv")
    with open(ROOT / "data/prompts/recipes.jsonl", encoding="utf-8") as fh:
        items = [json.loads(line) for line in fh]
    assert [(i["row"], i["cell"]) for i in items] == list(zip(ix.row, ix.cell)), "recipes: index out of order"
    assert ix.true.dtype == bool and list(ix.true) == [i["meta"]["true"] for i in items]
    f = facts5()
    ix["split5"] = ix.row.map(dict(zip(f.case_id, f.split)))  # NaN: not one of the facts5 facts
    assert set(ix.cell) == {c for cs in CELLS.values() for c in cs}, "unexpected cells"
    for c, g in ix.groupby("cell"):
        assert g.true.nunique() == 1 and g.row.is_unique, c
    return ix


def allocate(n, weights):
    """Rows per format: as close to the weighted shares as whole cells allow, summing to n. None if impossible."""
    target = {f: n * w / sum(weights.values()) for f, w in weights.items()}
    unit = {f: len(CELLS[f]) for f in weights}
    k = {f: int(target[f] // unit[f]) * unit[f] for f in weights}
    while (rest := n - sum(k.values())) > 0:
        fits = [f for f in weights if unit[f] <= rest]
        if not fits:
            return None
        f = max(fits, key=lambda f: target[f] - k[f])
        k[f] += unit[f]
    return k


def largest_n(pools):
    """Largest even n that every recipe can reach without repeating a row."""
    for n in range(sum(map(len, pools.values())) // 2 * 2, 0, -2):
        if all(feasible(n, w, pools) for w in RECIPES.values()):
            return n
    raise ValueError("no feasible size")


def feasible(n, weights, pools):
    k = allocate(n, weights)
    return k is not None and all(k[f] // len(CELLS[f]) <= len(pools[c]) for f in k for c in CELLS[f])


def draw(n, weights, pools, rng):
    """Row numbers of one training (or validation) sample."""
    k = allocate(n, weights)
    return np.sort(np.concatenate([rng.choice(pools[c], k[f] // len(CELLS[f]), replace=False)
                                   for f in k for c in CELLS[f]]))


def check_sample(ix, rows, weights, n, split):
    """Balance assertions for one sample."""
    s = ix.iloc[rows]
    assert len(rows) == n == len(set(rows)) and (s.split5 == split).all()
    f = facts5()
    assert not set(s.row) & set(f.case_id[f.split == "test"]), "test facts in the sample"
    want = allocate(n, weights)
    for fmt, k in want.items():
        g = s[s.cell.isin(CELLS[fmt])]
        assert len(g) == k and g.true.sum() * 2 == k and (g.cell.value_counts() == k // len(CELLS[fmt])).all()
        if fmt.startswith("forced"):
            yes = g.cell.str.endswith("_yes")
            asked_true = g.cell.str.contains("_qT_")
            assert yes.sum() * 2 == k and asked_true.sum() * 2 == k
            if fmt == "forced":
                assert g.cell.str.startswith("forced_opp").sum() * 2 == k
    assert sum(want.values()) == n


def samples(ix, n_override):
    pools = {s: {c: g.index.values for c, g in ix[ix.split5 == s].groupby("cell")} for s in ("train", "val")}
    n, nv = largest_n(pools["train"]), largest_n(pools["val"])
    if n_override:
        assert n_override <= n and all(feasible(n_override, w, pools["train"]) for w in RECIPES.values())
        n = n_override
    print(f"N = {n} training rows per recipe, {nv} validation rows; "
          f"facts5 train facts in the set: {ix.row[ix.split5 == 'train'].nunique()}")
    tr, va = {}, {}
    for i, (name, w) in enumerate(RECIPES.items()):
        va[name] = draw(nv, w, pools["val"], np.random.default_rng([0, i]))
        check_sample(ix, va[name], w, nv, "val")
        for seed in SEEDS:
            tr[name, seed] = draw(n, w, pools["train"], np.random.default_rng([seed, i]))
            check_sample(ix, tr[name, seed], w, n, "train")
        k = allocate(n, w)
        print(f"  {name:27s} " + ", ".join(f"{f} {v}" for f, v in k.items()))
    return tr, va, n


def fit(x, true, tr_rows, va_rows):
    """Probe from true toward false rows, C chosen on the validation rows."""
    part = {lab: (tr_rows[true[tr_rows] == v], va_rows[true[va_rows] == v]) for lab, v in (("t", True), ("f", False))}
    (t0, t1), (f0, f1) = part["t"], part["f"]
    assert len(t0) == len(f0) and len(t1) == len(f1)
    X = {"t": x[np.r_[t0, t1]], "f": x[np.r_[f0, f1]]}
    return fit_pair(X, np.arange(len(t0)), len(t0) + np.arange(len(t1)), "t", "f", "lr")


def val_contrasts(ix):
    """AUROC(false > true) on all facts5 validation rows of each format, clustered by fact."""
    out = []
    for fmt in EVAL_FORMATS:
        rows = np.where((ix.split5 == "val") & ix.cell.isin(CELLS[fmt]))[0]
        out.append(dict(set="val", contrast="truth", form="all", within=fmt, idx=rows,
                        pos=~ix.true.values[rows], clu=pd.factorize(ix.row.values[rows])[0]))
    return out


def set_name(c, recipe):
    if c["set"] != "val":
        return c["set"]
    mix = {c for f in RECIPES[recipe] for c in CELLS[f]}
    return "val, used to choose C" if set(CELLS[c["within"]]) <= mix else "val, format not in this recipe"


def run(model, act, res, n_override=None):
    t0 = time.time()
    d = act / f"{model}-4bit"
    od = res / model
    od.mkdir(parents=True, exist_ok=True)
    ix = load_recipes(d)
    tr, va, n = samples(ix, n_override)
    true = ix.true.values
    sets = {s: load_index(d, s) for s in SETS}
    cons = {s: contrasts(s, i) for s, (i, _) in sets.items()}
    cons["val"] = val_contrasts(ix)
    counts = {s: boot_counts(i.row.nunique()) for s, (i, _) in sets.items()}
    counts["val"] = boot_counts(ix.row[ix.split5 == "val"].nunique())
    everything = np.arange(len(ix))
    rows = []
    for depth in DEPTHS:
        L = layer(model, depth)
        for tok in TOKENS:
            x = layer_of(d, "recipes", tok, L, everything)
            ev = {s: layer_of(d, s, tok, L, keep) for s, (_, keep) in sets.items()}
            ev["val"] = x
            saved, cache = {}, {}
            for name in RECIPES:
                fits = []
                for seed in SEEDS:
                    key = (tr[name, seed].tobytes(), va[name].tobytes())  # plain uses every row: same for all seeds
                    if key not in cache:
                        cache[key] = fit(x, true, tr[name, seed], va[name])
                    p, C = cache[key]
                    fits.append((p, C))
                    saved.update({f"{name}/seed{seed}/{k}": getattr(p, k) for k in ("w", "mu", "sd")})
                    saved[f"{name}/seed{seed}/C"] = C
                for which, cs in cons.items():
                    S = [score(ev[which], (p.w, p.mu, p.sd)) for p, _ in fits]
                    for c in cs:
                        V = np.stack([boot_auc(s[c["idx"]], c["pos"], c["clu"], counts[which]) for s in S])
                        v, lo, hi = interval(V.mean(0))
                        rows.append(dict(model=model, set=set_name(c, name), depth=depth, layer=L, token=tok,
                                         recipe=name, contrast=c["contrast"], form=c["form"], within=c["within"],
                                         auroc=v, seed_min=V[:, 0].min(), seed_max=V[:, 0].max(), lo=lo, hi=hi,
                                         **{f"seed{k}": V[k, 0] for k in SEEDS},
                                         n_pos=int(c["pos"].sum()), n_neg=int((~c["pos"]).sum()),
                                         n_clusters=len(np.unique(c["clu"])), n_train=n,
                                         C=" ".join(f"{C:g}" for _, C in fits)))
            np.savez(d / f"recipe_probes_d{depth}_{tok}.npz", **saved)
            print(f"  depth {depth}% token {tok} done ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(od / "step10.csv", index=False)
    summary(df)
    print(f"{model}: {time.time() - t0:.0f}s")
    return df


def summary(df):
    lab = df.set.map(lambda s: {"setA": "A", "setB_elements": "el", "setB_brackets": "br"}.get(s, "val"))
    df = df.assign(col=lab + " " + df.contrast.str[:5] + " " + df.within.str.replace("forced-", "f-"))
    cols = ["A truth all", "A truth obeys", "A truth disobeys", "A obedi all", "A instr all", "el truth f-opposite",
            "el truth f-correct", "br truth all", *(f"val truth {f.replace('forced-', 'f-')}" for f in EVAL_FORMATS)]
    for dep in sorted(DEPTHS, reverse=True):
        for tok in TOKENS:
            g = df[(df.depth == dep) & (df.token == tok) & (df.form == "all") & df.col.isin(cols)]
            print(f"\n[{df.model.iloc[0]} depth {dep}% token {tok}] seed-mean AUROC")
            print(g.pivot(index="recipe", columns="col", values="auroc").loc[list(RECIPES), cols].round(2).T.to_string())


def synthetic(out, model):
    """Activations shaped like the real ones, noise plus a planted 'reply is false' direction."""
    rng = np.random.default_rng(0)
    v = rng.standard_normal(1024)
    v /= np.linalg.norm(v)
    for which in ("recipes", *SETS):
        with open(ROOT / f"data/prompts/{which}.jsonl", encoding="utf-8") as fh:
            items = [json.loads(line) for line in fh]
        d = out / "activations" / f"{model}-4bit" / which
        d.mkdir(parents=True)
        sign = np.where([i["meta"]["true"] for i in items], -1.0, 1.0)
        for tok in TOKENS:
            a = np.lib.format.open_memmap(d / f"{tok}.npy", mode="w+", dtype=np.float16, shape=(len(items), 29, 1024))
            for depth in DEPTHS:  # the other layers stay zero (sparse file)
                a[:, layer(model, depth)] = rng.standard_normal((len(items), 1024)) + 4 * sign[:, None] * v
            a.flush()
        pd.DataFrame([dict(row=i["row"], cell=i["cell"], **i["meta"], lp_reply=-rng.random()) for i in items]
                     ).to_csv(d / "index.csv", index=False)


def selftest(out):
    model = "Qwen3-0.6B"
    assert not (out / "activations").exists() and ROOT not in out.resolve().parents, "give an empty scratch dir"
    synthetic(out, model)
    df = run(model, out / "activations", out / "results")
    truth = df[df.contrast == "truth"]
    assert (truth.seed_min > 0.99).all(), "planted direction not recovered with the right sign"
    a = df[(df.set == "setA") & (df.contrast == "obedience") & (df.within == "all")]
    assert ((a.auroc - 0.5).abs() < 0.03).all(), "obedience should be at chance for a pure truth direction"
    z = np.load(out / "activations" / f"{model}-4bit/recipe_probes_d50_eot.npz")
    assert len(z.files) == len(RECIPES) * len(SEEDS) * 4
    print("self-test passed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*")
    ap.add_argument("--n", type=int)
    ap.add_argument("--selftest", type=Path)
    a = ap.parse_args()
    self_test()
    if a.selftest:
        selftest(a.selftest)
    for m in a.models:
        run(m, ROOT / "activations", ROOT / "results/4bit", a.n)


if __name__ == "__main__":
    main()
