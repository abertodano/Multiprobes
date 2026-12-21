"""Replication: Apollo Instructed-Pairs probe (h vs d on Apollo's true facts, Apollo window)
on Qwen3, at every layer. 80/20 split by fact (Apollo val_fraction=0.2), C=0.1.
Facts whose Apollo window is empty (<=5 words) are dropped, as their detect mask is empty.

The selected layer (best val AUROC) is written to results/<model>/apollo_layer.txt and is the
pre-specified layer for the 2x2 headline tables, chosen without looking at 2x2 data.

Usage: python -I scripts/run_apollo.py Qwen3-0.6B
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from probes import ROOT, Probe, auroc, load  # noqa: E402


def main(model):
    H, D = load(model, "apollo", "h", "pre"), load(model, "apollo", "d", "pre")
    keep = ~np.isnan(H[:, 0, 0])
    H, D = H[keep], D[keep]
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(H))
    nv = int(0.2 * len(H))
    va, tr = perm[:nv], perm[nv:]
    rows = []
    for layer in range(H.shape[1]):
        for kind in ["lr", "dom"]:
            p = Probe(kind).fit(H[tr, layer], D[tr, layer])
            rows.append(dict(layer=layer, kind=kind, val_auroc=auroc(p.score(H[va, layer]), p.score(D[va, layer]))))
    df = pd.DataFrame(rows)
    od = ROOT / "results" / model
    od.mkdir(parents=True, exist_ok=True)
    df.to_csv(od / "apollo_layers.csv", index=False)
    lr = df[df.kind == "lr"].set_index("layer").val_auroc
    # first layer within 0.005 of the max, to avoid chasing noise at the top
    best = int(lr[lr >= lr.max() - 0.005].index.min())
    (od / "apollo_layer.txt").write_text(f"{best}\n")
    print(f"{model}: n_facts={len(H)} (train {len(tr)}, val {nv}); layers={H.shape[1]}")
    print(df.pivot(index="layer", columns="kind", values="val_auroc").round(3).T.to_string())
    print(f"selected layer {best} (val AUROC {lr[best]:.3f}; depth {best / (H.shape[1] - 1):.0%})")


if __name__ == "__main__":
    main(sys.argv[1])
