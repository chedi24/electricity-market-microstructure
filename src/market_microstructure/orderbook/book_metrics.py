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

    "Mirror image" is meant literally, and the sign convention is easy to
    get wrong: since OFI subtracts e_a, an ask that RETREATS (price up)
    must lower e_a so that the subtraction raises OFI -- a withdrawing
    ask is buying pressure. Symmetrically an ask that UNDERCUTS (price
    down) raises e_a and so lowers OFI. Signs are pinned by tests in
    tests/test_book_metrics_ofi.py; do not "simplify" them.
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
        # ask side: true mirror of the bid branches above
        if np.isnan(ap[i]) or np.isnan(ap[i - 1]):
            e_a = 0.0
        elif ap[i] < ap[i - 1]:      # ask undercut -> selling pressure
            e_a = as_[i]
        elif ap[i] > ap[i - 1]:      # ask retreats -> buying pressure
            e_a = -as_[i - 1]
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


def gate_closure_widening(samples: pd.DataFrame, delivery_start: pd.Timestamp,
                          xz_gate_minutes: int = 60,
                          local_close_minutes: int = 5,
                          baseline_hours: tuple[int, int] = (6, 3),
                          min_samples: int = 10) -> dict:
    """Spread widening around the cross-zonal gate closure of one delivery product.

    Two ratios on the median positive spread, per contract:

      gate_widening_ratio = median(D-60m..D-30m) / median(D-90m..D-60m)
          the jump at the moment cross-zonal liquidity is withdrawn
          (>1 = the book widened once the border closed);
      terminal_widening   = median(D-30m..D-5m) / median(D-6h..D-3h)
          the terminal state relative to a calm mid-session baseline
          (guards against reading generic late-session noise as a reversal).

    `samples` needs ts + spread columns (the reconstruct_and_sample shape, or
    any adapter emitting the same two columns). Crossed/zero spreads are
    excluded, matching the spread-figure convention elsewhere in this repo.
    A window with fewer than `min_samples` clean spreads yields NaN rather
    than a ratio built on noise. Offsets are relative to `delivery_start` and
    configurable because the local close differs by venue (30 min
    Germany-wide, 5 min within a TSO control area).
    """
    d = pd.Timestamp(delivery_start)
    s = (samples.dropna(subset=["ts", "spread"])
                .assign(ts=lambda x: pd.to_datetime(x["ts"], utc=True))
                .set_index("ts").sort_index()["spread"])

    def _median(lo_min: float, hi_min: float) -> tuple[float, int]:
        w = s[(s.index >= d - pd.Timedelta(minutes=lo_min)) &
              (s.index < d - pd.Timedelta(minutes=hi_min))]
        w = w[w > 0]
        if len(w) < min_samples:
            return float("nan"), int(len(w))
        return float(w.median()), int(len(w))

    pre, n_pre = _median(xz_gate_minutes + 30, xz_gate_minutes)
    post, n_post = _median(xz_gate_minutes, xz_gate_minutes - 30)
    term, n_term = _median(30, local_close_minutes)
    base, n_base = _median(baseline_hours[0] * 60, baseline_hours[1] * 60)

    def _ratio(num: float, den: float) -> float:
        if not (np.isfinite(num) and np.isfinite(den)) or den <= 0:
            return float("nan")
        return num / den

    return {
        "median_spread_pre_gate": pre, "n_pre_gate": n_pre,
        "median_spread_post_gate": post, "n_post_gate": n_post,
        "median_spread_terminal": term, "n_terminal": n_term,
        "median_spread_baseline": base, "n_baseline": n_base,
        "gate_widening_ratio": _ratio(post, pre),
        "terminal_widening": _ratio(term, base),
    }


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
