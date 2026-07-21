"""Abnormal price impact of order-replacement events.

Section 5.6 of the paper flags exactly this gap: "reported impact is
conditional association, not causal impact... A next step is to report
abnormal impact relative to the unconditional future change within the same
contract and time-to-delivery bucket." This module implements that next
step: subtract the mean future mid change within the same (contract,
time-to-delivery bucket) from each event's raw future mid change, so a
generic drift near delivery isn't mistaken for event-specific information.
"""

from __future__ import annotations

import pandas as pd


def add_ttd_bucket(df: pd.DataFrame, contract_col: str = "contract_id",
                   ttd_col: str = "seconds_to_delivery", n_buckets: int = 10) -> pd.DataFrame:
    """Assign each row a time-to-delivery bucket, computed PER CONTRACT.

    Contracts differ in total session length (some open hours before
    delivery, some open minutes before), so a shared cutoff would be
    meaningless -- qcut is applied within each contract's own range. Falls
    back to a single bucket for a contract with too few distinct values to
    form `n_buckets` quantiles, rather than raising.
    """
    out = df.copy()

    def _bucket(s: pd.Series) -> pd.Series:
        try:
            b = pd.qcut(s, n_buckets, labels=False, duplicates="drop")
        except ValueError:
            return pd.Series(0, index=s.index)
        # qcut on near-constant data can collapse to a single edge and
        # return all-NaN instead of raising -- same fallback either way.
        return pd.Series(0, index=s.index) if b.isna().all() else b

    out["ttd_bucket"] = out.groupby(contract_col, group_keys=False)[ttd_col].apply(_bucket)
    return out


def abnormal_impact(df: pd.DataFrame, horizon_cols: list[str],
                    contract_col: str = "contract_id",
                    ttd_col: str = "seconds_to_delivery", n_buckets: int = 10) -> pd.DataFrame:
    """Add `abnormal_<horizon>` columns: the future mid change at that
    horizon, minus the unconditional mean future mid change within the same
    (contract, time-to-delivery bucket). What remains is impact above and
    beyond generic drift from being at that point in that contract's life.
    """
    out = add_ttd_bucket(df, contract_col, ttd_col, n_buckets)
    for h in horizon_cols:
        grp_mean = out.groupby([contract_col, "ttd_bucket"])[h].transform("mean")
        out[f"abnormal_{h}"] = out[h] - grp_mean
    return out


def impact_summary_by_class(df: pd.DataFrame, abnormal_cols: list[str],
                            class_col: str = "replacement_class",
                            location_col: str = "book_location",
                            side_col: str = "side") -> pd.DataFrame:
    """Mean/median abnormal impact by replacement class, book location and
    side, with a sample count -- the result table for the replacement-lead
    analysis (Figure-4-style, but net of contract/ttd drift)."""
    g = df.groupby([class_col, location_col, side_col], observed=True)
    out = g.size().rename("n").reset_index()
    for c in abnormal_cols:
        stats = (g[c].agg(["mean", "median"])
                 .rename(columns={"mean": f"{c}_mean", "median": f"{c}_median"})
                 .reset_index())
        out = out.merge(stats, on=[class_col, location_col, side_col])
    return out
