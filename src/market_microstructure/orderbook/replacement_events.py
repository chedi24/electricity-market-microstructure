"""Order-replacement event extraction and classification.

The paper's clearest lead: order replacements (M events) show a
side-dependent relation with future mid-price changes that additions and
deletions do not. This module builds the per-event dataset needed to dig
into that lead: old/new order state, pre-event book context, a trailing
volatility proxy, time-to-delivery, and forward mid-price changes at
several event-time horizons (matching Figure 4's x-axis).

One reconstruction pass per contract, reusing `OrderBookReconstructor`
without modifying it: on an "M" event the reconstructor's own `self.orders`
dict still holds the pre-replace (side, price, size) for that
(order_id, side) key at the moment we read it, immediately before calling
`apply()` for that same event -- the same trick `trade_impact.py` uses to
read the book around trades without touching reconstruction.py.

Like the rest of this package, functions here operate on ONE contract's
event stream; a calling script loops over contracts and attaches a
contract_id column, matching `reconstruct_and_sample` / `extract_trade_impacts`.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd

from .reconstruction import OrderBookReconstructor

DEFAULT_EVENT_HORIZONS = (1, 5, 10, 20, 50, 100)


def _push_mid(hist: deque, ts: pd.Timestamp, log_mid: float, lookback: pd.Timedelta) -> None:
    hist.append((ts, log_mid))
    cutoff = ts - lookback
    while hist and hist[0][0] < cutoff:
        hist.popleft()


def _trailing_vol(hist: deque) -> float:
    if len(hist) < 3:
        return float("nan")
    vals = np.array([v for _, v in hist])
    return float(np.std(np.diff(vals)))


def _imbalance(snap: dict, levels: int) -> float:
    bid = sum((snap.get(f"bid_sz_{i}") or 0.0) for i in range(1, levels + 1))
    ask = sum((snap.get(f"ask_sz_{i}") or 0.0) for i in range(1, levels + 1))
    denom = bid + ask
    return float("nan") if denom <= 0 else (bid - ask) / denom


def extract_replacement_events(events: pd.DataFrame, delivery_start,
                               levels: int = 5, vol_lookback_s: float = 300.0,
                               event_horizons: tuple[int, ...] = DEFAULT_EVENT_HORIZONS,
                               ) -> pd.DataFrame:
    """Replay a single-contract event stream once; one row per M (replace)
    event with old/new order state, pre-event book context, a trailing
    volatility proxy, time-to-delivery, and forward mid-price changes.

    Required columns: ts_event, action, side, price, size, order_id.
    Optional: sequence (tiebreak).

    Orphan modifies (a replace referencing an order_id the reconstructor
    never saw added) are silently excluded: they have no valid old state.

    Forward mid changes use event-time horizons (N book events later, not
    clock time), matching Figure 4. The forward mid is taken from the last
    known mid at-or-before that future event (forward-filled), the same
    "last known state" convention `reconstruct_and_sample` uses -- so a
    momentarily one-sided book at the horizon doesn't poison the target.
    """
    required = {"ts_event", "action", "side", "price", "size", "order_id"}
    missing = required - set(events.columns)
    if missing:
        raise KeyError(f"extract_replacement_events missing columns: {sorted(missing)}")
    if events.empty:
        return pd.DataFrame()

    delivery_start = pd.Timestamp(delivery_start)
    sort_keys = ["ts_event", "sequence"] if "sequence" in events.columns else ["ts_event"]
    ev = events.dropna(subset=["ts_event"]).sort_values(sort_keys).reset_index(drop=True)
    n = len(ev)

    recon = OrderBookReconstructor()
    mid_hist: deque = deque()
    lookback = pd.Timedelta(seconds=vol_lookback_s)
    mid_seq = np.full(n, np.nan)
    rows: list[dict] = []

    for i, (action, side, price, size, oid, ts) in enumerate(zip(
        ev["action"], ev["side"], ev["price"], ev["size"], ev["order_id"], ev["ts_event"],
    )):
        action_s, side_s = str(action), str(side)

        if action_s == "M" and pd.notna(oid):
            prev = recon.orders.get((int(oid), side_s))
            if prev is not None:
                snap = recon.book.snapshot(levels)
                _, old_price, old_size = prev
                rows.append({
                    "event_idx": i, "ts": ts, "order_id": int(oid), "side": side_s,
                    "old_price": old_price, "old_size": old_size,
                    "new_price": float(price) if pd.notna(price) else float("nan"),
                    "new_size": float(size) if pd.notna(size) else 0.0,
                    "best_bid_before": snap.get("best_bid"),
                    "best_ask_before": snap.get("best_ask"),
                    "spread_before": snap.get("spread"),
                    "mid_before": snap.get("mid"),
                    "bid_depth_before": snap.get("bid_sz_1"),
                    "ask_depth_before": snap.get("ask_sz_1"),
                    "top_imbalance_before": _imbalance(snap, 1),
                    "five_level_imbalance_before": _imbalance(snap, levels),
                    "realized_vol": _trailing_vol(mid_hist),
                    "seconds_to_delivery": (delivery_start - ts).total_seconds(),
                })

        recon.apply(action_s, side_s,
                   float(price) if pd.notna(price) else float("nan"),
                   float(size) if pd.notna(size) else 0.0,
                   int(oid) if pd.notna(oid) else -1)

        m = recon.book.mid()
        if m is not None and m > 0:
            mid_seq[i] = m
            _push_mid(mid_hist, ts, float(np.log(m)), lookback)

    out = pd.DataFrame(rows)
    if out.empty:
        return out.drop(columns=["event_idx"], errors="ignore")

    mid_filled = pd.Series(mid_seq).ffill().to_numpy()
    idx = out["event_idx"].to_numpy()
    for h in event_horizons:
        target = idx + h
        in_range = target < n
        j = np.clip(target, 0, n - 1)
        fut_mid = np.where(in_range, mid_filled[j], np.nan)
        out[f"fwd_mid_change_{h}"] = fut_mid - out["mid_before"]

    return out.drop(columns=["event_idx"])


def classify_replacements(df: pd.DataFrame, price_tol: float = 1e-9) -> pd.DataFrame:
    """Add `replacement_class` and `book_location` to a replacement-events
    frame (see `extract_replacement_events`).

    Paul's six named categories describe two different things: WHAT changed
    (quote improvement/withdrawal, size increase/reduction) and WHERE it
    happened (best-quote vs deeper-book). Rather than force a single choice
    among six exclusive buckets, this treats them as two orthogonal tags so
    every event is fully described. Flagging this explicitly since it's a
    design choice, not something the six-item list settles unambiguously --
    happy to change the resolution rule if the intent was different.

    replacement_class (priority order):
      'quote_improvement' - price moved toward the market (more aggressive)
      'quote_withdrawal'  - price moved away from the market (less aggressive)
      'size_increase'     - price unchanged, size grew
      'size_reduction'    - price unchanged, size shrank or unchanged

    book_location:
      'best_quote'  - the replaced order was resting at the best price on
                      its side immediately before the replace
      'deeper_book' - resting away from the touch, or touch undefined
                      (one-sided book before the replace)
    """
    out = df.copy()
    dp = (out["new_price"] - out["old_price"]).to_numpy(float)
    is_bid = (out["side"] == "B").to_numpy()

    moved_toward = np.where(is_bid, dp > price_tol, dp < -price_tol)
    moved_away = np.where(is_bid, dp < -price_tol, dp > price_tol)
    price_unchanged = ~moved_toward & ~moved_away
    size_grew = (out["new_size"] > out["old_size"]).to_numpy()

    out["replacement_class"] = np.select(
        [moved_toward, moved_away, price_unchanged & size_grew],
        ["quote_improvement", "quote_withdrawal", "size_increase"],
        default="size_reduction",
    )

    old_price = out["old_price"].to_numpy(float)
    best_bid = out["best_bid_before"].to_numpy(float)
    best_ask = out["best_ask_before"].to_numpy(float)
    at_touch = np.where(is_bid,
                        np.isclose(old_price, best_bid, atol=price_tol),
                        np.isclose(old_price, best_ask, atol=price_tol))
    out["book_location"] = np.where(at_touch, "best_quote", "deeper_book")
    return out


def add_distance_from_touch(df: pd.DataFrame) -> pd.DataFrame:
    """Add `distance_from_touch`: how far the replaced order's OLD price sat
    from the best quote on its side immediately before the replace (price
    units, >= 0). Complements the binary `book_location` tag from
    `classify_replacements` with a continuous measure, needed to test
    whether the replacement effect is stable across distance-from-touch
    buckets (item 7)."""
    out = df.copy()
    is_bid = (out["side"] == "B").to_numpy()
    old_price = out["old_price"].to_numpy(float)
    best_bid = out["best_bid_before"].to_numpy(float)
    best_ask = out["best_ask_before"].to_numpy(float)
    touch = np.where(is_bid, best_bid, best_ask)
    out["distance_from_touch"] = np.abs(old_price - touch)
    return out
