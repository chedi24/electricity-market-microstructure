"""L3 -> L2 order-book reconstruction from MBO events.

Book maintained from A/C/M/R only; T/F routed to a separate trade stream (on CME
Globex an execution is already expressed as Modifies reducing the resting order
plus a final Cancel, so applying T/F too would double-count).

Two defensive conventions, adopted so that correctness does not depend on
guarantees a single-venue feed happens to provide:
1. Events sorted by (ts_event, sequence), not file order, so a cancel can never
   be applied before its add when timestamps tie.
2. Order identity is (order_id, side), not order_id alone.

Neither binds on the GLBX sample: reconstructing NGM26 under file order,
timestamp-only and (ts_event, sequence) gives an identical crossed fraction
(0.000520) and identical orphan counts (189 cancels, 68 modifies), and the feed
contains no order_id appearing on both sides across 24.6M (contract, order_id)
pairs. The orphans are capture-boundary artefacts: orders already resting when
the window opened, whose later cancels match no key under any ordering. Both
conventions are kept because an M7/XBID consumer merges streams from several
NEMOs and can assume neither property.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .book import L2Book

BOOK_ACTIONS = {"A", "C", "M", "R"}
F_SNAPSHOT = 8  # Databento flag bit: record is part of the opening-book snapshot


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
                self.stats.orphan_modifies += 1
                return
            p_side, p_price, p_size = prev
            self.book.remove(p_side, p_price, p_size)
            self.book.add(side, price, size)
            self.orders[(order_id, side)] = (side, price, size)
            self.stats.modifies += 1

        self.stats.applied += 1


def reconstruct_and_sample(events: pd.DataFrame, sample_freq: str = "1s", levels: int = 5) -> pd.DataFrame:
    """Replay a single-symbol MBO event stream and sample book observables.

    Required cols: ts_event, action, side, price, size, order_id.
    Optional: sequence (tiebreaker), flags (snapshot suppression).
    """
    required = {"ts_event", "action", "side", "price", "size", "order_id"}
    missing = required - set(events.columns)
    if missing:
        raise KeyError(f"reconstruct_and_sample missing columns: {sorted(missing)}")
    if events.empty:
        return pd.DataFrame()

    recon = OrderBookReconstructor()
    rows: list[dict] = []
    sort_keys = ["ts_event", "sequence"] if "sequence" in events.columns else ["ts_event"]
    ev = events.dropna(subset=["ts_event"]).sort_values(sort_keys)
    if ev.empty:
        return pd.DataFrame()
    bucket = ev["ts_event"].dt.floor(sample_freq)
    flags = ev["flags"].to_numpy() if "flags" in ev.columns else None

    cur = None
    for i, (b, action, side, price, size, oid) in enumerate(zip(
        bucket, ev["action"], ev["side"], ev["price"], ev["size"], ev["order_id"],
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

    if cur is not None:
        snap = recon.book.snapshot(levels)
        snap["ts"] = cur
        rows.append(snap)

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out[["ts"] + [c for c in out.columns if c != "ts"]].reset_index(drop=True)
    return out
