"""Book-derived metrics computed from sampled L2 observables.

Operates on the output of ``reconstruct_and_sample`` (one row per time bucket),
so it is vendor-agnostic: any adapter producing the same sampled columns gets
the same metrics.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_microprice_imbalance(samples: pd.DataFrame) -> pd.DataFrame:
    """Top-level size imbalance in [-1, 1]: (bid_sz1 - ask_sz1)/(bid_sz1+ask_sz1)."""
    out = samples.copy()
    if {"bid_sz_1", "ask_sz_1"}.issubset(out.columns):
        denom = (out["bid_sz_1"].fillna(0) + out["ask_sz_1"].fillna(0)).replace(0, np.nan)
        out["top_imbalance"] = (out["bid_sz_1"].fillna(0) - out["ask_sz_1"].fillna(0)) / denom
    return out


def order_flow_imbalance(samples: pd.DataFrame) -> pd.Series:
    """Cont-style OFI on the best level between consecutive samples.

    For each step, the bid contribution e_b is:
      +bid_sz_now      if best bid price rose
      -bid_sz_prev     if best bid price fell
      (bid_sz_now - bid_sz_prev) if price unchanged
    The ask contribution e_a is the mirror image; OFI = e_b - e_a.
    Returns a Series aligned to `samples` (first row NaN).
    """
    need = {"best_bid", "best_ask", "bid_sz_1", "ask_sz_1"}
    if not need.issubset(samples.columns) or len(samples) < 2:
        return pd.Series(np.nan, index=samples.index)

    bp = samples["best_bid"].to_numpy(float)
    ap = samples["best_ask"].to_numpy(float)
    bs = samples["bid_sz_1"].to_numpy(float)
    as_ = samples["ask_sz_1"].to_numpy(float)

    ofi = np.full(len(samples), np.nan)
    for i in range(1, len(samples)):
        # bid side
        if np.isnan(bp[i]) or np.isnan(bp[i - 1]):
            e_b = 0.0
        elif bp[i] > bp[i - 1]:
            e_b = bs[i]
        elif bp[i] < bp[i - 1]:
            e_b = -bs[i - 1]
        else:
            e_b = bs[i] - bs[i - 1]
        # ask side
        if np.isnan(ap[i]) or np.isnan(ap[i - 1]):
            e_a = 0.0
        elif ap[i] > ap[i - 1]:
            e_a = as_[i - 1]
        elif ap[i] < ap[i - 1]:
            e_a = -as_[i]
        else:
            e_a = as_[i] - as_[i - 1]
        ofi[i] = e_b - e_a
    return pd.Series(ofi, index=samples.index, name="ofi")


def event_rate_breakdown(events: pd.DataFrame, freq: str = "1min") -> pd.DataFrame:
    """Counts of A/C/M/R/T events per time bucket (for the event-rate plot)."""
    if events.empty or "action" not in events.columns:
        return pd.DataFrame()
    e = events.copy()
    e["bucket"] = e["ts_event"].dt.floor(freq)
    out = (e.groupby(["bucket", "action"]).size()
           .unstack(fill_value=0).sort_index())
    return out


def summarize(samples: pd.DataFrame, symbol: str | None = None) -> dict:
    """One-row summary of spread/depth/OFI for an orderbook_summary table."""
    if samples.empty:
        return {}
    ofi = order_flow_imbalance(samples)
    # Reconstruction-quality check: on a correctly reconstructed venue book the
    # best bid should be strictly below the best ask. A non-trivial crossed
    # fraction signals a reconstruction error (missed cancels, bad sequencing,
    # orphan handling) — NOT a market fact. Watch this on real data.
    both = samples[["best_bid", "best_ask"]].dropna()
    crossed_frac = float((both["best_bid"] >= both["best_ask"]).mean()) if len(both) else float("nan")
    row = {
        "symbol": symbol,
        "n_samples": len(samples),
        "crossed_frac": crossed_frac,
        "mean_spread": float(samples["spread"].mean(skipna=True)),
        "median_spread": float(samples["spread"].median(skipna=True)),
        "mean_top_bid_depth": float(samples.get("bid_sz_1", pd.Series(dtype=float)).mean(skipna=True)),
        "mean_top_ask_depth": float(samples.get("ask_sz_1", pd.Series(dtype=float)).mean(skipna=True)),
        "mean_ofi": float(np.nanmean(ofi)) if ofi.notna().any() else float("nan"),
        "std_ofi": float(np.nanstd(ofi)) if ofi.notna().any() else float("nan"),
    }
    return row
