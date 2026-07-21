"""Conservative executable-price backtest for a single reconstructed book.

Item 10: unlike the two-zone cross-border harness in `backtest_harness.py`
(built for the FR/DE coupling gate), this simulates trading a directional
signal against ONE book, charging what an execution desk actually pays:

  latency  : a signal decided at time t can only be acted on at t + latency_s;
             the fill uses the book as it stood at that LATER time, not the
             one the signal was computed from.
  book-walk: filling `trade_size` may consume more than the top level, so
             the execution price is the size-weighted average across
             however many levels are consumed, not just best bid/ask.
  fee      : a flat per-unit exchange fee, charged in addition to walking cost.
  capacity : if the depth available within the walked levels covers less
             than `min_fill_frac` of the intended size, the trade is
             skipped entirely (conservative) rather than pretending a thin
             book absorbs it.

Needs depth-level columns (bid_px_i/bid_sz_i, ask_px_i/ask_sz_i) exactly as
produced by `reconstruct_and_sample` / `L2Book.snapshot`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .backtest_harness import _drawdown


def _walk_book(levels_px: np.ndarray, levels_sz: np.ndarray,
               trade_size: float) -> tuple[float, float]:
    """Size-weighted average execution price walking ordered price levels
    (best first) up to `trade_size`. Returns (avg_price, filled_size);
    filled_size < trade_size if the walked levels run out of depth. NaN
    avg_price if nothing could be filled."""
    remaining = trade_size
    notional = 0.0
    filled = 0.0
    for px, sz in zip(levels_px, levels_sz):
        if remaining <= 0 or not np.isfinite(px) or not np.isfinite(sz) or sz <= 0:
            continue
        take = min(remaining, sz)
        notional += take * px
        filled += take
        remaining -= take
        if remaining <= 0:
            break
    if filled <= 0:
        return float("nan"), 0.0
    return notional / filled, filled


def simulate_execution(samples: pd.DataFrame, position: pd.Series, trade_size: float,
                       latency_s: float = 1.0, fee_per_mwh: float = 0.045,
                       levels: int = 5, min_fill_frac: float = 0.8) -> pd.DataFrame:
    """Execute a target-position series against a reconstructed book with
    book-walking, latency and fees.

    `samples` needs ts, mid, bid_px_1..levels/bid_sz_1..levels,
    ask_px_1..levels/ask_sz_1..levels. `position` gives the desired
    position AT the signal time (aligned to `samples`' index); the
    resulting trade only fills `latency_s` later, walking the book as it
    stood at that later timestamp. A trade whose fillable depth is below
    `min_fill_frac` of the intended size is skipped entirely (capacity
    constraint) -- position and cost are attributed to the EXECUTION row,
    not the signal row, so PnL between signal and fill uses the OLD position.

    Returns ts, mid, position (actual, post-fill), cost, gross_pnl, net_pnl,
    filled_frac, capacity_constrained.
    """
    s = samples.reset_index(drop=True).copy()
    n = len(s)
    pos = position.reindex(s.index).fillna(0.0).to_numpy(float)
    ts_ns = np.asarray(pd.DatetimeIndex(s["ts"]).as_unit("ns").asi8, dtype=np.int64)
    exec_target = ts_ns + int(latency_s * 1e9)
    exec_idx = np.clip(np.searchsorted(ts_ns, exec_target, side="left"), 0, n - 1)

    dpos = np.diff(pos, prepend=0.0)
    pos_delta = np.zeros(n)
    cost = np.zeros(n)
    filled_frac_arr = np.full(n, np.nan)
    capacity_constrained = np.zeros(n, dtype=bool)

    for i in range(n):
        change = dpos[i]
        if change == 0:
            continue
        j = int(exec_idx[i])
        side = "ask" if change > 0 else "bid"
        px_cols = [f"{side}_px_{k}" for k in range(1, levels + 1)]
        sz_cols = [f"{side}_sz_{k}" for k in range(1, levels + 1)]
        px_levels = s.loc[j, px_cols].to_numpy(float)
        sz_levels = s.loc[j, sz_cols].to_numpy(float)

        want = abs(change) * trade_size
        avg_px, filled = _walk_book(px_levels, sz_levels, want)
        frac = filled / want if want > 0 else 0.0
        prior = filled_frac_arr[j]
        filled_frac_arr[j] = frac if np.isnan(prior) else max(prior, frac)

        if frac < min_fill_frac or not np.isfinite(avg_px):
            capacity_constrained[j] = True
            continue

        pos_delta[j] += np.sign(change) * (filled / trade_size)
        mid_at_signal = float(s["mid"].iloc[i])
        walk_cost = abs(avg_px - mid_at_signal) * filled
        cost[j] += walk_cost + fee_per_mwh * filled

    position_actual = np.cumsum(pos_delta)
    mid = s["mid"].to_numpy(float)
    gross_pnl = np.zeros(n)
    gross_pnl[1:] = position_actual[:-1] * np.diff(mid)
    net_pnl = gross_pnl - cost

    return pd.DataFrame({
        "ts": s["ts"], "mid": mid, "position": position_actual,
        "cost": cost, "gross_pnl": gross_pnl, "net_pnl": net_pnl,
        "filled_frac": filled_frac_arr, "capacity_constrained": capacity_constrained,
    })


def executable_report(sim: pd.DataFrame, periods_per_year: float) -> dict:
    """Sharpe, max drawdown, turnover, fill rate and a plain-text
    recommendation on the executable-backtest output."""
    r = sim["net_pnl"].to_numpy(float)
    n = len(r)
    if n == 0:
        return {"n_periods": 0}

    equity = np.cumsum(r)
    mean, sd = float(np.mean(r)), float(np.std(r))
    sharpe = mean / sd * np.sqrt(periods_per_year) if sd > 0 else float("nan")
    mdd, mdd_dur = _drawdown(equity)
    turnover = float(np.abs(np.diff(sim["position"].to_numpy(float), prepend=0.0)).sum())

    attempted = sim["filled_frac"].dropna()
    mean_fill = float(attempted.mean()) if len(attempted) else float("nan")

    if np.isfinite(sharpe) and sharpe > 0.5 and equity[-1] > 0:
        rec = ("Net positive after book-walking, fees, and latency, with Sharpe "
              "above 0.5. Worth a small pilot with live capacity monitoring, "
              "not full-size deployment yet.")
    elif equity[-1] > 0:
        rec = ("Marginally positive net PnL but Sharpe too low to be conclusive "
              "on this sample. Do not commit capital without a longer track record.")
    else:
        rec = ("Net negative once book-walking, fees, latency and capacity are "
              "included. Do not trade this signal at this size and latency.")

    return {
        "n_periods": n,
        "cum_net_pnl": round(float(equity[-1]), 6),
        "sharpe": round(sharpe, 3) if np.isfinite(sharpe) else float("nan"),
        "max_drawdown": round(mdd, 6),
        "max_drawdown_periods": mdd_dur,
        "total_turnover": round(turnover, 4),
        "n_trades_attempted": int(attempted.count()) if len(attempted) else 0,
        "n_trades_capacity_constrained": int(sim["capacity_constrained"].sum()),
        "mean_fill_fraction": round(mean_fill, 4) if np.isfinite(mean_fill) else float("nan"),
        "total_cost": round(float(sim["cost"].sum()), 6),
        "recommendation": rec,
    }
