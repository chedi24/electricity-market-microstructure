"""Stability of the replacement-impact effect across cuts of the data.

Item 7: the paper's replacement result (Section 5.6) is "promising but
preliminary." Before treating it as a real, usable signal, test whether it
holds up when the data is sliced by product, delivery hour, quarter index,
market regime (volatility), replacement size, and distance from the touch --
or whether it is concentrated in one slice and vanishes elsewhere.

'Market regime' is operationalised here as a quantile bucket of the
`realized_vol` column already produced by `extract_replacement_events`
(low/medium/high recent volatility) -- the one cutting dimension in Paul's
list without an obvious literal column, flagged here as a design choice
rather than assumed silently.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _safe_qcut(s: pd.Series, n_buckets: int) -> pd.Series:
    try:
        b = pd.qcut(s, n_buckets, labels=False, duplicates="drop")
    except ValueError:
        return pd.Series(0, index=s.index)
    return pd.Series(0, index=s.index) if b.isna().all() else b


def add_cut_columns(df: pd.DataFrame, manifest: pd.DataFrame | None = None,
                    contract_col: str = "contract_id",
                    n_size_buckets: int = 4, n_vol_buckets: int = 4,
                    n_distance_buckets: int = 4) -> pd.DataFrame:
    """Derive the cutting dimensions used by `stability_across_cut`.

    delivery_hour / quarter_index need a delivery_start timestamp per
    contract, joined from an optional `manifest` (contract_id ->
    delivery_start, optionally product_name). size_bucket, vol_regime and
    distance_bucket are derived from columns already present in a
    replacement-events frame (old_size/new_size, realized_vol,
    distance_from_touch -- see `add_distance_from_touch`).
    """
    out = df.copy()

    if manifest is not None:
        keep = [c for c in ("delivery_start", "product_name") if c in manifest.columns]
        m = manifest[[contract_col] + keep].drop_duplicates(contract_col)
        out = out.merge(m, on=contract_col, how="left")
        if "delivery_start" in out.columns:
            ds = pd.to_datetime(out["delivery_start"], utc=True)
            out["delivery_hour"] = ds.dt.hour
            out["quarter_index"] = ds.dt.minute // 15 + 1

    if {"old_size", "new_size"}.issubset(out.columns):
        size = out[["old_size", "new_size"]].max(axis=1)
        out["size_bucket"] = _safe_qcut(size, n_size_buckets)
    if "realized_vol" in out.columns:
        out["vol_regime"] = _safe_qcut(out["realized_vol"], n_vol_buckets)
    if "distance_from_touch" in out.columns:
        out["distance_bucket"] = _safe_qcut(out["distance_from_touch"], n_distance_buckets)

    return out


def _t_stat(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2:
        return float("nan")
    sd = x.std(ddof=1)
    if sd == 0:
        return float("nan")
    return float(x.mean() / (sd / np.sqrt(n)))


def stability_across_cut(df: pd.DataFrame, abnormal_col: str, cut_col: str,
                         class_col: str = "replacement_class", min_n: int = 30) -> pd.DataFrame:
    """Per (cut value, replacement class): mean abnormal impact, n, and a
    one-sample t-stat against zero, alongside the pooled (whole-sample)
    mean for the same class -- so a cut-level value can be compared
    directly to the baseline it should be consistent with.

    Cut groups with fewer than `min_n` observations are dropped rather than
    reported on an unreliable sample.
    """
    pooled = df.groupby(class_col)[abnormal_col].mean().rename("pooled_mean")
    pooled_n = df.groupby(class_col)[abnormal_col].count().rename("pooled_n")

    rows = []
    for (cut_val, cls), g in df.groupby([cut_col, class_col], dropna=False):
        vals = g[abnormal_col].dropna().to_numpy(float)
        if len(vals) < min_n:
            continue
        rows.append({cut_col: cut_val, class_col: cls,
                    "mean": float(vals.mean()), "n": int(len(vals)),
                    "t_stat": _t_stat(vals)})
    out = pd.DataFrame(rows, columns=[cut_col, class_col, "mean", "n", "t_stat"])
    if out.empty:
        return out

    out = out.merge(pooled, on=class_col, how="left").merge(pooled_n, on=class_col, how="left")
    out["same_sign_as_pooled"] = np.sign(out["mean"]) == np.sign(out["pooled_mean"])
    return out.sort_values([class_col, cut_col]).reset_index(drop=True)


def stability_summary(stability_table: pd.DataFrame,
                      class_col: str = "replacement_class") -> pd.DataFrame:
    """One row per replacement class: how many cut-groups survived the
    min_n filter, what fraction agree in sign with the pooled effect, and
    the spread (max-min) of per-cut means. A stable effect has high
    sign-consistency and a spread small relative to the pooled mean's size;
    a large spread or low sign-consistency means the effect is concentrated
    in one slice, not general.
    """
    if stability_table.empty:
        return pd.DataFrame(columns=[class_col, "n_cuts", "sign_consistency",
                                     "mean_range", "pooled_mean"])
    rows = []
    for cls, g in stability_table.groupby(class_col):
        rows.append({
            class_col: cls, "n_cuts": int(len(g)),
            "sign_consistency": float(g["same_sign_as_pooled"].mean()),
            "mean_range": float(g["mean"].max() - g["mean"].min()),
            "pooled_mean": float(g["pooled_mean"].iloc[0]),
        })
    return pd.DataFrame(rows)
