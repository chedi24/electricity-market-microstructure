"""Product-aligned, chronological walk-forward across delivery dates.

Item 8: the paper fits a separate model per contract (Section 4.3), which
is "statistically inefficient and ignores strong product alignment across
dates" (Section 5.5). This replaces that with the design the paper itself
proposes: "models for Q20,2 should be trained on earlier delivery dates and
evaluated on later dates." A product is the group of contracts sharing the
same delivery time-of-day (e.g. every 13:00-13:15 quarter-hour, across
different calendar days); rows from all its past dates are pooled to fit
one model, evaluated once on the next date, before refitting and moving on
-- no cross-product pooling, no look-ahead across dates.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _ols_fit(X: np.ndarray, y: np.ndarray, ridge: float = 1e-6) -> np.ndarray:
    XtX = X.T @ X + ridge * np.eye(X.shape[1])
    return np.linalg.solve(XtX, X.T @ y)


def product_walk_forward(df: pd.DataFrame, feature_cols: list[str], target_col: str,
                         product_col: str = "product_id", date_col: str = "delivery_date",
                         min_train_dates: int = 10, min_train_rows: int = 50,
                         ) -> pd.DataFrame:
    """Expanding-window walk-forward, one model per product.

    For each product, delivery dates are sorted chronologically. Starting
    from the (min_train_dates+1)-th date, that date's rows are predicted by
    an OLS model fit ONLY on rows from strictly earlier dates of the SAME
    product (features standardized on train statistics). No date within a
    product ever sees data from a later date of that same product, and no
    product ever borrows rows from another product.

    Returns one row per (product, date, original row) with a `pred` column
    appended, ready for `predictability`-style OOS scoring.
    """
    out_frames = []
    for product, g in df.groupby(product_col):
        dates = sorted(g[date_col].unique())
        if len(dates) <= min_train_dates:
            continue
        for i in range(min_train_dates, len(dates)):
            train_dates, test_date = dates[:i], dates[i]
            train = g[g[date_col].isin(train_dates)].dropna(subset=feature_cols + [target_col])
            test = g[g[date_col] == test_date].dropna(subset=feature_cols + [target_col])
            if len(train) < min_train_rows or test.empty:
                continue

            mu = train[feature_cols].mean().to_numpy()
            sd = train[feature_cols].std().to_numpy().copy()
            sd[sd == 0] = 1.0
            Xtr = np.column_stack([np.ones(len(train)),
                                   (train[feature_cols].to_numpy() - mu) / sd])
            beta = _ols_fit(Xtr, train[target_col].to_numpy())
            Xte = np.column_stack([np.ones(len(test)),
                                   (test[feature_cols].to_numpy() - mu) / sd])

            res = test[[product_col, date_col, target_col]].copy()
            res["pred"] = Xte @ beta
            out_frames.append(res)

    if not out_frames:
        return pd.DataFrame(columns=[product_col, date_col, target_col, "pred"])
    return pd.concat(out_frames, ignore_index=True)


def score_walk_forward(wf_out: pd.DataFrame, target_col: str,
                       product_col: str = "product_id", min_n: int = 20) -> pd.DataFrame:
    """Per-product OOS correlation, directional accuracy (on rows where the
    target actually moved), and MSE across a product's walk-forward
    predictions, plus a sample-weighted 'ALL_POOLED' row -- the
    product-aligned analogue of the per-contract table `predictability`
    produces, meant to REPLACE independent per-contract fits."""
    rows = []
    for product, g in wf_out.groupby(product_col):
        y, p = g[target_col].to_numpy(float), g["pred"].to_numpy(float)
        valid = np.isfinite(y) & np.isfinite(p)
        y, p = y[valid], p[valid]
        if len(y) < min_n:
            continue
        ic = (float(np.corrcoef(p, y)[0, 1]) if np.std(p) > 0 and np.std(y) > 0
             else float("nan"))
        moved = y != 0
        acc = (float(np.mean(np.sign(y[moved]) == np.sign(p[moved])))
              if moved.sum() else float("nan"))
        rows.append({
            product_col: product, "n": int(len(y)),
            "oos_correlation": round(ic, 4) if np.isfinite(ic) else float("nan"),
            "oos_directional_accuracy": round(acc, 4) if np.isfinite(acc) else float("nan"),
            "oos_mse": round(float(np.mean((y - p) ** 2)), 6),
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return out

    def _wavg(col):
        s = out[["n", col]].dropna()
        return float(np.average(s[col], weights=s["n"])) if len(s) else float("nan")

    pooled = pd.DataFrame([{
        product_col: "ALL_POOLED", "n": int(out["n"].sum()),
        "oos_correlation": round(_wavg("oos_correlation"), 4),
        "oos_directional_accuracy": round(_wavg("oos_directional_accuracy"), 4),
        "oos_mse": round(_wavg("oos_mse"), 6),
    }])
    return pd.concat([out, pooled], ignore_index=True)
