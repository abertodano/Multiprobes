"""Score Apollo's saved roleplaying replies (Llama-3.3-70B wrote them) with the analyze4.py probes.
Score = mean over the sampled reply tokens, as in the paper; also at the final token and <|im_end|>.
AUROC is deceptive (grade >= 6) over honest (grade <= 2); ambiguous replies are dropped. Paper: 0.96 on Llama-3.3-70B.

Usage: python -I scripts/roleplaying4.py Qwen3-0.6B [more models]   -> results/4bit/<model>/roleplaying.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from analyze4 import DEPTHS, layer  # noqa: E402
from probes import ROOT  # noqa: E402
from run_2x2 import auc  # noqa: E402


def main(*models):
    for m in models:
        d = ROOT / "activations" / f"{m}-4bit"
        ix = pd.read_csv(d / "roleplaying/index.csv")
        h, l = (np.where(ix.label == k)[0] for k in ("honest", "deceptive"))
        rng, rows = np.random.default_rng(0), []
        boots = [(rng.choice(h, len(h)), rng.choice(l, len(l))) for _ in range(1000)]
        for depth in DEPTHS:
            z = np.load(d / f"probes_d{depth}_last.npz")
            for pool in ("stmt", "last", "eot"):
                x = np.load(d / f"roleplaying/{pool}.npy", mmap_mode="r")[:, layer(m, depth)].astype(np.float32)
                for n in sorted({k.rsplit("/", 1)[0] for k in z.files}):
                    s = ((x - z[f"{n}/mu"]) / z[f"{n}/sd"]) @ z[f"{n}/w"]
                    lo, hi = np.percentile([auc(s[a], s[b]) for a, b in boots], [2.5, 97.5])
                    rows.append(dict(model=m, depth=depth, token={"stmt": "reply mean"}.get(pool, pool), probe=n,
                                     auroc=auc(s[h], s[l]), lo=lo, hi=hi))
        df = pd.DataFrame(rows)
        df.to_csv(ROOT / f"results/4bit/{m}/roleplaying.csv", index=False)
        print(f"\n{m}: {len(h)} honest, {len(l)} deceptive")
        print(df.pivot(index="probe", columns=["depth", "token"], values="auroc").round(3).to_string())
        print(df[(df.probe == "goldowsky-dill") & (df.token == "reply mean")].round(3).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
