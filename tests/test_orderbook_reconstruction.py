"""Order-book reconstruction tests against synthetic A/C/M/R/T sequences."""

import pandas as pd

from market_microstructure.orderbook.book import L2Book
from market_microstructure.orderbook.reconstruction import (
    OrderBookReconstructor,
    reconstruct_and_sample,
)


def apply_seq(seq):
    r = OrderBookReconstructor()
    for action, side, price, size, oid in seq:
        r.apply(action, side, price, size, oid)
    return r


def test_adds_build_levels():
    r = apply_seq([
        ("A", "B", 3.00, 5, 1),
        ("A", "B", 3.00, 3, 2),
        ("A", "A", 3.02, 4, 3),
    ])
    assert r.book.bids == {3.00: 8}
    assert r.book.asks == {3.02: 4}
    assert r.book.best_bid() == 3.00
    assert r.book.best_ask() == 3.02
    assert abs(r.book.spread() - 0.02) < 1e-9


def test_cancel_removes_and_drops_empty_level():
    r = apply_seq([
        ("A", "B", 3.00, 5, 1),
        ("A", "B", 3.00, 3, 2),
        ("C", "B", 3.00, 5, 1),
    ])
    assert r.book.bids == {3.00: 3}
    r.apply("C", "B", 3.00, 3, 2)
    assert r.book.bids == {}


def test_modify_reduce_keeps_level():
    r = apply_seq([
        ("A", "A", 4184.75, 14, 1),
        ("M", "A", 4184.75, 7, 1),
        ("M", "A", 4184.75, 6, 1),
    ])
    assert r.book.asks == {4184.75: 6}


def test_modify_price_change_moves_level():
    r = apply_seq([
        ("A", "B", 3.00, 5, 1),
        ("M", "B", 2.99, 5, 1),
    ])
    assert r.book.bids == {2.99: 5}


def test_reset_clears_book_midstream():
    r = apply_seq([
        ("A", "B", 3.00, 5, 1),
        ("A", "A", 3.02, 4, 2),
        ("R", "N", float("nan"), 0, -1),
        ("A", "B", 3.10, 2, 3),
    ])
    assert r.book.bids == {3.10: 2}
    assert r.book.asks == {}
    assert r.stats.resets == 1


def test_trade_and_fill_do_not_touch_book():
    r = apply_seq([
        ("A", "A", 3.02, 4, 1),
        ("T", "B", 3.02, 1, 0),
        ("F", "A", 3.02, 1, 1),
    ])
    assert r.book.asks == {3.02: 4}
    assert r.stats.skipped_nonbook == 2


def test_orphan_cancel_counted_not_crashed():
    r = apply_seq([("C", "B", 3.00, 5, 999)])
    assert r.book.bids == {}
    assert r.stats.orphan_cancels == 1


def test_microprice_between_mid_and_touch():
    b = L2Book()
    b.add("B", 3.00, 9)
    b.add("A", 3.02, 1)
    assert abs(b.mid() - 3.01) < 1e-9
    assert b.microprice() > 3.01


def test_sampling_produces_one_row_per_bucket():
    ts = pd.to_datetime([
        "2026-05-14 00:00:00.1", "2026-05-14 00:00:00.4",
        "2026-05-14 00:00:01.2", "2026-05-14 00:00:02.0",
    ], utc=True)
    ev = pd.DataFrame({
        "ts_event": ts,
        "action": ["A", "A", "A", "A"],
        "side": ["B", "A", "B", "A"],
        "price": [3.00, 3.02, 3.01, 3.03],
        "size": [5, 4, 2, 1],
        "order_id": [1, 2, 3, 4],
    })
    samples = reconstruct_and_sample(ev, sample_freq="1s", levels=3)
    assert len(samples) == 3
    assert samples.iloc[-1]["best_ask"] == 3.02


def test_sequence_ordering_resolves_cancel_before_add():
    ts = pd.Timestamp("2026-05-14 13:00:00", tz="UTC")
    ev = pd.DataFrame({
        "ts_event": [ts, ts, ts],
        "sequence": [2, 1, 3],
        "action":   ["C", "A", "A"],
        "side":     ["A", "A", "A"],
        "price":    [3.02, 3.02, 3.03],
        "size":     [4, 4, 2],
        "order_id": [99, 99, 100],
    })
    samples = reconstruct_and_sample(ev, sample_freq="1s", levels=5)
    assert len(samples) == 1
    row = samples.iloc[0]
    assert row["best_ask"] == 3.03
    assert row["ask_sz_1"] == 2
