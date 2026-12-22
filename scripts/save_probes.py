"""Save the fitted probes used in password_2x2.py to probes/<model>.npz + probes/<model>.json (CPU only).

Seven probes per model at the 28% layer: six CounterFact pair probes (last token, C picked on val) and the
Apollo replication probe (Apollo window, C=0.1, all usable facts). Score = ((x - mu) / sd) @ w.
npz keys: <probe>/w, <probe>/mu, <probe>/sd. Layer uses the HF hidden_states index (0 = embeddings).

Usage: python -I scripts/save_probes.py Qwen3-0.6B [more models]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from password_2x2 import build_probes  # noqa: E402
from probes import PAIRS, ROOT, Probe, load  # noqa: E402
from run_2x2 import LAYER, auc  # noqa: E402


def load_probes(model):
    z = np.load(ROOT / "probes" / f"{model}.npz")
    out = {}
    for k in sorted({n.rsplit("/", 1)[0] for n in z.files}):
        p = Probe()
        p.w, p.mu, p.sd = (z[f"{k}/{a}"] for a in ("w", "mu", "sd"))
        out[k] = p
    return out


def main(*models):
    od = ROOT / "probes"
    od.mkdir(exist_ok=True)
    te = np.where(pd.read_csv(ROOT / "data/facts.csv").split == "test")[0]
    for m in models:
        probes, home = build_probes(m)
        np.savez(od / f"{m}.npz", **{f"{k}/{a}": getattr(p, a) for k, p in probes.items() for a in ("w", "mu", "sd")})
        meta = {k: dict(model=m, layer=LAYER[m], C=p.C, train_pool="pre" if k == "apollo" else "last",
                        train_cells=["apollo/h", "apollo/d"] if k == "apollo" else list(PAIRS[k]),
                        home_eval_cells=["hT", "dT"] if k == "apollo" else list(PAIRS[k]),
                        home_test_auroc=float(home[k][0]), home_mean_gap=home[k][1]) for k, p in probes.items()}
        (od / f"{m}.json").write_text(json.dumps(meta, indent=1))
        # check: reloaded probes reproduce the published last-token table
        T = pd.read_csv(ROOT / "results" / m / "transfer_last.csv")
        T = T[T.kind == "lr"].set_index(["train", "eval"]).auroc
        R, worst = load_probes(m), 0
        for k, (a, b) in PAIRS.items():
            s = [R[k].score(load(m, "cells", c, "last", LAYER[m])[te]) for c in (a, b)]
            worst = max(worst, abs(auc(*s) - T[k, k]))
        print(f"{m}: saved {len(probes)} probes; max |AUROC - transfer_last.csv| = {worst:.1e}")


if __name__ == "__main__":
    main(*sys.argv[1:])
