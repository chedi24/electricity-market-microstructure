"""Tests for event-level trade-impact extraction against hand-built sequences."""

import numpy as np
import pandas as pd

from market_microstructure.orderbook.trade_impact import extract_trade_impacts


def _ev(rows, t0="2026-05-14 13:00:00"):
    base = pd.Timestamp(t0, tz="UTC")
    recs = []
    for dt_s, seq, action, side, price, size, oid in rows:
        recs.append({
            "ts_event": base + pd.Timedelta(seconds=dt_s),
            "sequence": seq, "action": action, "side": side,
            "price": price, "size": size, "order_id": oid,
        })
    return pd.DataFrame(recs)


def test_buy_trade_lifts_mid_positive_instant_impact():
    # Book: bid 3.00, ask 3.02 (mid 3.01). A buy consumes the ask; the only ask
    # remaining is re-quoted at 3.03 -> mid moves up to 3.015. Positive impact.
    ev = _ev([
        (0, 1, "A", "B", 3.00, 5, 1),   # bid
        (0, 2, "A", "A", 3.02, 4, 2),   # ask  -> mid 3.01
        (0, 3, "A", "A", 3.03, 4, 4),   # deeper ask
        (1, 4, "T", "B", 3.02, 4, 0),   # buy trade hits best ask (aggressor B)
        (1, 5, "C", "A", 3.02, 4, 2),   # resting ask 3.02 consumed -> best ask now 3.03
    ])
    imp = extract_trade_impacts(ev, settle_seconds=1.0)
    assert len(imp) == 1
    row = imp.iloc[0]
    assert np.isclose(row["mid_before"], 3.01)            # before the fill's C
    assert np.isclose(row["mid_after_instant"], 3.015)    # after same-ts C applied
    assert row["impact_instant"] > 0                      # buy -> mid up -> positive


def test_sell_trade_sign():
    ev = _ev([
        (0, 1, "A", "B", 3.00, 5, 1),
        (0, 2, "A", "B", 2.99, 5, 3),
        (0, 3, "A", "A", 3.02, 4, 2),   # mid 3.01
        (1, 4, "T", "A", 3.00, 5, 0),   # sell trade (aggressor A) hits best bid
        (1, 5, "C", "B", 3.00, 5, 1),   # best bid 3.00 consumed -> best bid 2.99
    ])
    imp = extract_trade_impacts(ev, settle_seconds=1.0)
    row = imp.iloc[0]
    assert np.isclose(row["mid_before"], 3.01)
    assert np.isclose(row["mid_after_instant"], 3.005)    # mid drops to (2.99+3.02)/2
    assert row["impact_settled"] > 0                      # sell * (down move) > 0


def test_no_trades_returns_empty():
    ev = _ev([(0, 1, "A", "B", 3.00, 5, 1), (0, 2, "A", "A", 3.02, 4, 2)])
    assert extract_trade_impacts(ev).empty


def test_settled_uses_later_book():
    # mid moves further AFTER the instant packet; settled should capture more.
    ev = _ev([
        (0, 1, "A", "B", 3.00, 5, 1),
        (0, 2, "A", "A", 3.02, 4, 2),
        (0, 3, "A", "A", 3.03, 4, 4),
        (1, 4, "T", "B", 3.02, 4, 0),
        (1, 5, "C", "A", 3.02, 4, 2),    # instant: mid -> 3.015
        (3, 6, "C", "A", 3.03, 4, 4),    # 2s later best ask gone -> mid undefined? keep a deeper ask
        (3, 7, "A", "A", 3.05, 4, 5),    # settled mid -> (3.00+3.05)/2 = 3.025
    ])
    imp = extract_trade_impacts(ev, settle_seconds=3.0)
    row = imp.iloc[0]
    assert np.isclose(row["mid_after_instant"], 3.015)
    assert np.isclose(row["mid_after_settled"], 3.025)
    assert row["impact_settled"] > row["impact_instant"]
