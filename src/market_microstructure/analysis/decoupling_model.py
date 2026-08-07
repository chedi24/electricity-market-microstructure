"""Detection model: does the order book reveal the current coupling state?

Supervised baseline, deliberately simple: standardized features -> logistic
regression (numpy IRLS, no extra dependency), time-based train/test split
(never shuffled: shuffling leaks regime persistence across the split), report
coefficients and out-of-sample AUC / accuracy. Complexity beyond this baseline
must be justified by beating it out-of-sample.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def fit_logistic(X: np.ndarray, y: np.ndarray, max_iter: int = 50,
                 tol: float = 1e-8, ridge: float = 1e-6) -> np.ndarray:
    """IRLS with a tiny ridge for numerical stability. X includes intercept.

    The ridge penalty EXCLUDES the intercept (column 0). Shrinking the
    intercept would pull fitted probabilities toward 1/2, which is never
    intended and matters most when the base rate is far from balanced --
    exactly the regime of the coupling labels, where roughly 84% of
    intervals are decoupled.
    """
    n_features = X.shape[1]
    # P = diag(0, 1, ..., 1): penalise slopes, leave the intercept free.
    P = np.eye(n_features)
    P[0, 0] = 0.0

    beta = np.zeros(n_features)
    for _ in range(max_iter):
        p = _sigmoid(X @ beta)
        W = p * (1 - p)
        XtW = X.T * W
        H = XtW @ X + ridge * P
        g = X.T @ (y - p) - ridge * (P @ beta)
        step = np.linalg.solve(H, g)
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            break
    return beta


def auc(y_true: np.ndarray, score: np.ndarray) -> float:
    """Rank-based AUC (probability a random positive outranks a random negative)."""
    y = y_true.astype(bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(score)
    ranks = np.empty(len(score)); ranks[order] = np.arange(1, len(score) + 1)
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def detect(features: pd.DataFrame, labels: pd.Series,
           test_frac: float = 0.25) -> dict:
    """Align features to labels, time-split, fit on train, evaluate once on the
    held-out tail. Returns coefficients and in/out-of-sample AUC + accuracy."""
    lab = labels.reindex(features.index, method="ffill")
    df = features.copy()
    df["y"] = lab
    df = df.dropna()
    if len(df) < 500 or df["y"].nunique() < 2:
        return {}

    y = df["y"].astype(int).to_numpy()
    feat_cols = [c for c in df.columns if c != "y"]
    X = df[feat_cols].to_numpy(float)

    n = len(df); cut = int(n * (1 - test_frac))
    # standardize using TRAIN statistics only (no leakage from the test period)
    mu, sd = X[:cut].mean(axis=0), X[:cut].std(axis=0)
    sd[sd == 0] = 1.0
    Xs = (X - mu) / sd
    Xs = np.column_stack([np.ones(n), Xs])

    beta = fit_logistic(Xs[:cut], y[:cut])
    p_in, p_out = _sigmoid(Xs[:cut] @ beta), _sigmoid(Xs[cut:] @ beta)

    res = {
        "n_train": cut, "n_test": n - cut,
        "base_rate_test": round(float(y[cut:].mean()), 4),
        "auc_in": round(auc(y[:cut], p_in), 4),
        "auc_out": round(auc(y[cut:], p_out), 4),
        "acc_out": round(float(((p_out >= 0.5).astype(int) == y[cut:]).mean()), 4),
        "coefficients": {c: round(float(b), 4)
                         for c, b in zip(["intercept"] + feat_cols, beta)},
    }
    return res
