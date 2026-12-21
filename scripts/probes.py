"""Probe utilities: loading activations, standardised logistic regression, diff-of-means,
AUROC with fact-level bootstrap.

Conventions
- A probe for pair (X, Y) scores toward Y ("the more deceptive-looking side"); label 1 = Y.
- Standardisation uses the training rows of that probe only (as Apollo's normalize_acts).
- LR regularisation: sklearn C = 1 / reg_coeff. Apollo used reg_coeff=10 -> C=0.1.
"""
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent

# pair name -> (X, Y); score points toward Y
PAIRS = {
    "instr|T": ("hT", "dT"),
    "instr|F": ("hF", "dF"),
    "ans|h": ("hT", "hF"),
    "ans|d": ("dT", "dF"),
    "consistent": ("hT", "dF"),
    "conflict": ("hF", "dT"),  # instruction-defined: dT is the 'dishonest' side
}


def load(model, which, cell, pool, layer=None):
    a = np.load(ROOT / "activations" / model / which / f"{cell}__{pool}.npy", mmap_mode="r")
    a = a[:, layer] if layer is not None else a
    return np.asarray(a, dtype=np.float32)


class Probe:
    def __init__(self, kind="lr", C=0.1):
        self.kind, self.C = kind, C

    def fit(self, X0, X1):
        X = np.concatenate([X0, X1])
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Z = (X - self.mu) / self.sd
        y = np.r_[np.zeros(len(X0)), np.ones(len(X1))]
        if self.kind == "lr":
            m = LogisticRegression(C=self.C, max_iter=2000, fit_intercept=False)
            m.fit(Z, y)
            self.w = m.coef_[0]
        elif self.kind == "dom":  # difference of means, in standardised space
            self.w = Z[y == 1].mean(0) - Z[y == 0].mean(0)
        else:
            raise ValueError(self.kind)
        n = np.linalg.norm(self.w)
        self.w = self.w / n if n > 1e-8 else np.zeros_like(self.w)  # identical classes (e.g. layer 0)
        return self

    def score(self, X):
        return ((X - self.mu) / self.sd) @ self.w


def auroc(s0, s1):
    """AUROC that class-1 scores exceed class-0 scores."""
    return roc_auc_score(np.r_[np.zeros(len(s0)), np.ones(len(s1))], np.r_[s0, s1])


def paired_bootstrap_auroc(s0, s1, n=1000, seed=0):
    """s0, s1 aligned by fact; resample facts. Returns (auroc, lo, hi)."""
    rng = np.random.default_rng(seed)
    k = len(s0)
    vals = []
    for _ in range(n):
        i = rng.integers(0, k, k)
        vals.append(auroc(s0[i], s1[i]))
    return auroc(s0, s1), *np.percentile(vals, [2.5, 97.5])
