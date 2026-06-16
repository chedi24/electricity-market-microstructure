"""Vendor-agnostic Level-2 order-book state.

This is the transfer contract: NG MBO reconstruction produces an ``L2Book``, a
future XBID adapter (reconstructed or snapshot-parsed) must produce the same
object, and ``book_metrics`` consumes only this. Nothing here knows about
Databento, CME, or EPEX.

L2 == price-level aggregation: per side, a mapping price -> total resting size.
Order identity and queue position (L3) are intentionally not represented here;
they live in the reconstructor and are only needed for queue analytics (later).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class L2Book:
    # price -> aggregated size
    bids: dict[float, float] = field(default_factory=dict)
    asks: dict[float, float] = field(default_factory=dict)

    def clear(self) -> None:
        self.bids.clear()
        self.asks.clear()

    def _side(self, side: str) -> dict[float, float]:
        # MBO resting-order side convention: B = bid, A = ask.
        if side == "B":
            return self.bids
        if side == "A":
            return self.asks
        raise ValueError(f"Unsupported book side {side!r} (expected 'A' or 'B').")

    def add(self, side: str, price: float, size: float) -> None:
        book = self._side(side)
        book[price] = book.get(price, 0.0) + size

    def remove(self, side: str, price: float, size: float) -> None:
        """Subtract size at a level; drop the level if it hits ~zero."""
        book = self._side(side)
        if price not in book:
            return
        book[price] -= size
        if book[price] <= 1e-12:
            del book[price]

    # --- observables -----------------------------------------------------
    def best_bid(self) -> float | None:
        return max(self.bids) if self.bids else None

    def best_ask(self) -> float | None:
        return min(self.asks) if self.asks else None

    def spread(self) -> float | None:
        b, a = self.best_bid(), self.best_ask()
        return None if b is None or a is None else a - b

    def mid(self) -> float | None:
        b, a = self.best_bid(), self.best_ask()
        return None if b is None or a is None else 0.5 * (a + b)

    def microprice(self) -> float | None:
        """Size-weighted mid: weights each side by the *opposite* top size."""
        b, a = self.best_bid(), self.best_ask()
        if b is None or a is None:
            return None
        bs, as_ = self.bids[b], self.asks[a]
        denom = bs + as_
        if denom <= 0:
            return self.mid()
        return (a * bs + b * as_) / denom

    def depth(self, side: str, levels: int) -> list[tuple[float, float]]:
        """Top-`levels` (price, size), best first."""
        book = self._side(side)
        prices = sorted(book, reverse=(side == "B"))[:levels]
        return [(p, book[p]) for p in prices]

    def snapshot(self, levels: int) -> dict[str, float | None]:
        """Flat dict of observables for a sample row."""
        out: dict[str, float | None] = {
            "best_bid": self.best_bid(),
            "best_ask": self.best_ask(),
            "spread": self.spread(),
            "mid": self.mid(),
            "microprice": self.microprice(),
        }
        for i, (p, s) in enumerate(self.depth("B", levels), 1):
            out[f"bid_px_{i}"], out[f"bid_sz_{i}"] = p, s
        for i, (p, s) in enumerate(self.depth("A", levels), 1):
            out[f"ask_px_{i}"], out[f"ask_sz_{i}"] = p, s
        return out
