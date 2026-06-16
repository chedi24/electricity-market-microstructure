"""L3 -> L2 order-book reconstruction from MBO events.

Maintains a per-order map keyed by order_id and an aggregated ``L2Book``.

Book maintenance uses **A, C, M, R only**. On CME Globex (verified against
Databento's order-lifecycle docs) an execution against a resting order is
expressed as Modify events that walk its size down and a final Cancel — so the
size reduction is already in the A/C/M stream. Applying T/F as well would
double-count. T/F/N are therefore *not* book events here; the MBO adapter routes
T events to a separate trade stream for cross-checking against Dataset A.

Queue-priority nuance (documented for later queue analytics, not used for L2):
a size-reducing Modify keeps priority; a size-increasing or price-changing
Modify loses it. L2 depth ignores intra-level priority, so we treat Modify as
"set this order's (price, size)".

Robustness: C/M referencing an unknown order_id (possible when a stream starts
mid-session with no snapshot) are counted as orphans and skipped, not crashed on.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .book import L2Book

BOOK_ACTIONS = {"A", "C", "M", "R"}

# Databento flag bits (bitfield). Records loading the opening book carry F_SNAPSHOT.
F_SNAPSHOT = 8


@dataclass
class ReconStats:
    applied: int = 0
    adds: int = 0
    cancels: int = 0
    modifies: int = 0
    resets: int = 0
    orphan_cancels: int = 0
    orphan_modifies: int = 0
    skipped_nonbook: int = 0


@dataclass
class OrderBookReconstructor:
    book: L2Book = field(default_factory=L2Book)
    # order_id -> (side, price, size)
    # keyed by (order_id, side): order_id is only unique per instrument-side on CME
    orders: dict[tuple[int, str], tuple[str, float, float]] = field(default_factory=dict)
    stats: ReconStats = field(default_factory=ReconStats)

    def apply(self, action: str, side: str, price: float, size: float, order_id: int) -> None:
        if action not in BOOK_ACTIONS:
            self.stats.skipped_nonbook += 1
            return

        if action == "R":
            self.book.clear()
            self.orders.clear()
            self.stats.resets += 1
            self.stats.applied += 1
            return

        if action == "A":
            if side not in ("A", "B"):
                return
            self.book.add(side, price, size)
            self.orders[(order_id, side)] = (side, price, size)
            self.stats.adds += 1

        elif action == "C":
            prev = self.orders.pop((order_id, side), None)
            if prev is None:
                self.stats.orphan_cancels += 1
                return
            p_side, p_price, p_size = prev
            self.book.remove(p_side, p_price, p_size)
            self.stats.cancels += 1

        elif action == "M":
            prev = self.orders.get((order_id, side))
            if prev is None:
                # Unknown order: drop, do NOT synthesize liquidity. With correct
                # (ts_event, sequence) ordering a genuine modify always follows its add.
                self.stats.orphan_modifies += 1
                return
            p_side, p_price, p_size = prev
            self.book.remove(p_side, p_price, p_size)
            self.book.add(side, price, size)
            self.orders[(order_id, side)] = (side, price, size)
            self.stats.modifies += 1

        self.stats.applied += 1


def reconstruct_and_sample(
    events: pd.DataFrame,
    sample_freq: str = "1s",
    levels: int = 5,
) -> pd.DataFrame:
    """Replay a single-symbol MBO event stream and sample book observables.

    ``events`` must be time-sorted with columns:
    ts_event (UTC), action, side, price, size, order_id.
    Returns one row per ``sample_freq`` bucket carrying the book state as of the
    last event in that bucket.
    """
    required = {"ts_event", "action", "side", "price", "size", "order_id"}
    missing = required - set(events.columns)
    if missing:
        raise KeyError(f"reconstruct_and_sample missing columns: {sorted(missing)}")
    if events.empty:
        return pd.DataFrame()

    recon = OrderBookReconstructor()
    rows: list[dict] = []
    # An event with no parseable timestamp can't be time-located; drop it rather
    # than crash the run (real multi-GB feeds contain occasional malformed rows).
    sort_keys = ["ts_event", "sequence"] if "sequence" in events.columns else ["ts_event"]
    ev = events.dropna(subset=["ts_event"]).sort_values(sort_keys)
    if ev.empty:
        return pd.DataFrame()
    bucket = ev["ts_event"].dt.floor(sample_freq)

    flags = ev["flags"].to_numpy() if "flags" in ev.columns else None
    cur = None
    for i, (ts, b, action, side, price, size, oid) in enumerate(zip(
        ev["ts_event"], bucket, ev["action"], ev["side"],
        ev["price"], ev["size"], ev["order_id"],
    )):
        in_snapshot = bool(flags is not None and (int(flags[i]) & F_SNAPSHOT))
        if cur is not None and b != cur and not in_snapshot:
            snap = recon.book.snapshot(levels)
            snap["ts"] = cur
            rows.append(snap)
        recon.apply(str(action), str(side),
                    float(price) if pd.notna(price) else float("nan"),
                    float(size) if pd.notna(size) else 0.0,
                    int(oid) if pd.notna(oid) else -1)
        if not in_snapshot:
            cur = b

    if cur is not None:  # flush final bucket
        snap = recon.book.snapshot(levels)
        snap["ts"] = cur
        rows.append(snap)

    out = pd.DataFrame(rows)
    if not out.empty:
        cols = ["ts"] + [c for c in out.columns if c != "ts"]
        out = out[cols].reset_index(drop=True)
    return out
