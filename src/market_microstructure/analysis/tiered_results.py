"""Per-quality-tier headline statistics.

Item 3 of the follow-up plan: repeat every headline statistic (spread,
depth, gate/terminal widening, stylized facts, predictability) separately
for each quality tier from `orderbook.quality`, instead of pooling all
1,191 contracts -- including the tail that is crossed for a large fraction
of its life. If a result is stable across tiers, it is robust to
reconstruction noise; if it moves a lot between 'good' and 'rejected', it
was partly a reconstruction artefact, exactly the caveat the paper raises
about the kurtosis estimates and the predictability/impact numbers.

Deliberately generic: works on ANY per-contract results table (the
orderbook summary, stylized facts, predictability, gate-widening), not
hardcoded to one -- join, then summarize.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

_TIER_ORDER = ("good", "usable", "rejected")


def join_tier(results: pd.DataFrame, tiers: pd.DataFrame,
             contract_col: str = "contract_id",
             tier_col: str = "quality_tier") -> pd.DataFrame:
    """Left-join a per-contract results table onto its quality tier.

    Contracts in `results` with no matching row in `tiers` get tier NaN
    rather than being silently dropped -- worth cross-checking against the
    manifest reconciliation (item 1) if this ever fires.
    """
    if contract_col not in results.columns:
        raise KeyError(f"'{contract_col}' not in results columns: {list(results.columns)}")
    t = tiers[[contract_col, tier_col]].drop_duplicates(contract_col)
    return results.merge(t, on=contract_col, how="left")


def tier_summary(results_with_tier: pd.DataFrame, metric_cols: list[str] | None = None,
                 tier_col: str = "quality_tier", contract_col: str = "contract_id",
                 tier_order: tuple[str, ...] = _TIER_ORDER) -> pd.DataFrame:
    """Median / mean / n per (tier, metric), long format.

    If `metric_cols` is None, every numeric column other than the tier and
    contract-id columns is used (an id column is not a metric, even though
    it is numeric). Every (tier, metric) combination in `tier_order`
    appears in the output even if a tier has zero contracts for that
    metric (n=0, median/mean NaN), so downstream reports always have the
    same shape. Rows whose tier is NaN (unreconciled contract_id) are
    excluded here on purpose -- that gap belongs to the item-1 reconciliation,
    not this summary.
    """
    df = results_with_tier.copy()
    if metric_cols is None:
        metric_cols = [c for c in df.select_dtypes(include=[np.number]).columns
                      if c not in (tier_col, contract_col)]

    computed = []
    for tier, g in df.groupby(tier_col, dropna=False):
        if pd.isna(tier):
            continue
        for c in metric_cols:
            s = g[c].dropna()
            computed.append({
                "quality_tier": tier, "metric": c,
                "median": float(s.median()) if len(s) else float("nan"),
                "mean": float(s.mean()) if len(s) else float("nan"),
                "n": int(len(s)),
            })
    computed_df = pd.DataFrame(computed, columns=["quality_tier", "metric", "median", "mean", "n"])

    full_index = pd.MultiIndex.from_product([tier_order, metric_cols],
                                            names=["quality_tier", "metric"])
    out = (computed_df.set_index(["quality_tier", "metric"])
                     .reindex(full_index)
                     .reset_index())
    out["n"] = out["n"].fillna(0).astype(int)

    rank = {t: i for i, t in enumerate(tier_order)}
    out["_rank"] = out["quality_tier"].map(rank).fillna(len(tier_order))
    return out.sort_values(["metric", "_rank"]).drop(columns="_rank").reset_index(drop=True)


def compare_tiers(summary: pd.DataFrame, metric: str,
                  reference_tier: str = "good") -> pd.DataFrame:
    """For one metric, express each tier's median as a ratio to the
    reference tier's median -- the number that answers 'does this result
    hold up on good-quality contracts, or was it partly inflated by the
    crossed/one-sided tail'."""
    m = summary[summary["metric"] == metric].set_index("quality_tier")
    if reference_tier not in m.index or not np.isfinite(m.loc[reference_tier, "median"]):
        raise ValueError(f"reference tier '{reference_tier}' missing or non-finite "
                         f"for metric '{metric}'")
    ref = m.loc[reference_tier, "median"]
    out = m.reset_index()
    out["ratio_to_reference"] = out["median"] / ref
    return out
