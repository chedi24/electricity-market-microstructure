"""Event-level trade impact: mid-price around each trade, at true event resolution.

Replays a single-symbol MBO stream once, recording the book mid after every
event, then reads three mids per trade:
  mid_before          : mid just before the trade's packet (excludes the fill's
                        own book reductions, which arrive as later M/C at same ts)
  mid_after_instant   : mid after all same-timestamp events are applied
  mid_after_settled   : prevailing mid `settle_seconds` later (real book, not a grid)

This avoids the 1-second-sampling smear that collapses marginal impact toward
zero. impact = aggressor_sign * (mid_after - mid_before), for each definition.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .reconstruction import OrderBookReconstructor


def extract_trade_impacts(events: pd.DataFrame, settle_seconds: float = 1.0) -> pd.DataFrame:
    required = {"ts_event", "action", "side", "price", "size", "order_id"}
    if events.empty or (required - set(events.columns)):
        return pd.DataFrame()
    sort_keys = ["ts_event", "sequence"] if "sequence" in events.columns else ["ts_event"]
    ev = events.dropna(subset=["ts_event"]).sort_values(sort_keys).reset_index(drop=True)
    n = len(ev)
    if n == 0:
        return pd.DataFrame()

    actions = ev["action"].astype(str).to_numpy()
    sides = ev["side"].astype(str).to_numpy()
    prices = pd.to_numeric(ev["price"], errors="coerce").to_numpy(float)
    sizes = pd.to_numeric(ev["size"], errors="coerce").to_numpy(float)
    oids = pd.to_numeric(ev["order_id"], errors="coerce").to_numpy()
    tns = pd.DatetimeIndex(ev["ts_event"]).as_unit("ns").asi8.astype(np.int64)

    # One reconstruction pass; record mid after each event.
    recon = OrderBookReconstructor()
    mid_seq = np.full(n, np.nan)
    for i in range(n):
        recon.apply(actions[i], sides[i],
                    prices[i] if prices[i] == prices[i] else float("nan"),
                    sizes[i] if sizes[i] == sizes[i] else 0.0,
                    int(oids[i]) if oids[i] == oids[i] else -1)
        m = recon.book.mid()
        if m is not None:
            mid_seq[i] = m

    ti = np.where(actions == "T")[0]
    if len(ti) == 0:
        return pd.DataFrame()

    settle_ns = int(settle_seconds * 1e9)
    mid_before = np.where(ti > 0, mid_seq[np.clip(ti - 1, 0, n - 1)], np.nan)
    last_same = np.searchsorted(tns, tns[ti], side="right") - 1
    mid_instant = mid_seq[np.clip(last_same, 0, n - 1)]
    k = np.searchsorted(tns, tns[ti] + settle_ns, side="left")
    mid_settled = np.where(k > 0, mid_seq[np.clip(k - 1, 0, n - 1)], np.nan)

    sign = np.where(sides[ti] == "B", 1.0, np.where(sides[ti] == "A", -1.0, np.nan))
    out = pd.DataFrame({
        "ts": ev["ts_event"].to_numpy()[ti],
        "side": sides[ti],
        "sign": sign,
        "size": sizes[ti],
        "price": prices[ti],
        "mid_before": mid_before,
        "mid_after_instant": mid_instant,
        "mid_after_settled": mid_settled,
    })
    out["impact_instant"] = out["sign"] * (out["mid_after_instant"] - out["mid_before"])
    out["impact_settled"] = out["sign"] * (out["mid_after_settled"] - out["mid_before"])
    return out.dropna(subset=["sign", "mid_before"]).reset_index(drop=True)
