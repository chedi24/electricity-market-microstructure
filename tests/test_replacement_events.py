"""Tests for replacement-event extraction and classification."""

import numpy as np
import pandas as pd

from market_microstructure.orderbook.replacement_events import (
    classify_replacements, extract_replacement_events,
)

DELIVERY = pd.Timestamp("2026-06-17 17:00:00", tz="UTC")


def _ev(rows, t0="2026-06-17 13:00:00"):
    base = pd.Timestamp(t0, tz="UTC")
    recs = []
    for dt_s, action, side, price, size, oid in rows:
        recs.append({"ts_event": base + pd.Timedelta(seconds=dt_s), "action": action,
                    "side": side, "price": price, "size": size, "order_id": oid})
    return pd.DataFrame(recs)


def test_replacement_captures_old_and_new_state():
    ev = _ev([
        (0, "A", "B", 3.00, 5, 1),
        (0, "A", "A", 3.02, 4, 2),
        (1, "M", "B", 3.01, 7, 1),   # bid moves up and grows
    ])
    out = extract_replacement_events(ev, DELIVERY)
    assert len(out) == 1
    row = out.iloc[0]
    assert np.isclose(row["old_price"], 3.00) and np.isclose(row["old_size"], 5)
    assert np.isclose(row["new_price"], 3.01) and np.isclose(row["new_size"], 7)
    assert np.isclose(row["best_bid_before"], 3.00)
    assert np.isclose(row["best_ask_before"], 3.02)
    assert np.isclose(row["mid_before"], 3.01)


def test_orphan_modify_excluded():
    ev = _ev([
        (0, "A", "B", 3.00, 5, 1),
        (0, "A", "A", 3.02, 4, 2),
        (1, "M", "B", 3.01, 7, 999),   # never added -> orphan modify
    ])
    out = extract_replacement_events(ev, DELIVERY)
    assert out.empty


def test_seconds_to_delivery_computed():
    ev = _ev([
        (0, "A", "B", 3.00, 5, 1),
        (0, "A", "A", 3.02, 4, 2),
        (1, "M", "B", 3.01, 7, 1),
    ], t0="2026-06-17 16:00:00")
    out = extract_replacement_events(ev, DELIVERY)
    expected = (DELIVERY - pd.Timestamp("2026-06-17 16:00:01", tz="UTC")).total_seconds()
    assert np.isclose(out.iloc[0]["seconds_to_delivery"], expected)


def test_forward_mid_change_event_horizon():
    # after the replace, three more events step the ask down, moving mid down
    ev = _ev([
        (0, "A", "B", 3.00, 5, 1),
        (0, "A", "A", 3.02, 4, 2),
        (1, "M", "B", 3.00, 7, 1),      # replacement event, event_idx=2
        (2, "M", "A", 3.01, 4, 2),      # mid -> 3.005
        (3, "M", "A", 3.00, 4, 2),      # mid -> 3.00
        (4, "M", "A", 2.99, 4, 2),      # mid -> 2.995
    ])
    out = extract_replacement_events(ev, DELIVERY, event_horizons=(1, 2, 3))
    row = out.iloc[0]
    assert np.isclose(row["mid_before"], 3.01)
    assert np.isclose(row["fwd_mid_change_1"], 3.005 - 3.01)
    assert np.isclose(row["fwd_mid_change_2"], 3.00 - 3.01)
    assert np.isclose(row["fwd_mid_change_3"], 2.995 - 3.01)


def test_forward_mid_change_out_of_range_is_nan():
    ev = _ev([
        (0, "A", "B", 3.00, 5, 1),
        (0, "A", "A", 3.02, 4, 2),
        (1, "M", "B", 3.00, 7, 1),
    ])
    out = extract_replacement_events(ev, DELIVERY, event_horizons=(1, 100))
    assert np.isnan(out.iloc[0]["fwd_mid_change_100"])


def test_empty_events_returns_empty_frame():
    out = extract_replacement_events(pd.DataFrame(columns=[
        "ts_event", "action", "side", "price", "size", "order_id"]), DELIVERY)
    assert out.empty


# --- classification ---------------------------------------------------------

def _row(side, old_price, new_price, old_size, new_size, best_bid, best_ask):
    return {"side": side, "old_price": old_price, "new_price": new_price,
            "old_size": old_size, "new_size": new_size,
            "best_bid_before": best_bid, "best_ask_before": best_ask}


def test_bid_price_up_is_improvement():
    df = pd.DataFrame([_row("B", 3.00, 3.01, 5, 5, 3.00, 3.02)])
    out = classify_replacements(df)
    assert out.iloc[0]["replacement_class"] == "quote_improvement"


def test_bid_price_down_is_withdrawal():
    df = pd.DataFrame([_row("B", 3.00, 2.99, 5, 5, 3.00, 3.02)])
    out = classify_replacements(df)
    assert out.iloc[0]["replacement_class"] == "quote_withdrawal"


def test_ask_price_down_is_improvement():
    df = pd.DataFrame([_row("A", 3.02, 3.01, 4, 4, 3.00, 3.02)])
    out = classify_replacements(df)
    assert out.iloc[0]["replacement_class"] == "quote_improvement"


def test_ask_price_up_is_withdrawal():
    df = pd.DataFrame([_row("A", 3.02, 3.03, 4, 4, 3.00, 3.02)])
    out = classify_replacements(df)
    assert out.iloc[0]["replacement_class"] == "quote_withdrawal"


def test_same_price_bigger_size_is_increase():
    df = pd.DataFrame([_row("B", 3.00, 3.00, 5, 8, 3.00, 3.02)])
    out = classify_replacements(df)
    assert out.iloc[0]["replacement_class"] == "size_increase"


def test_same_price_smaller_size_is_reduction():
    df = pd.DataFrame([_row("B", 3.00, 3.00, 5, 2, 3.00, 3.02)])
    out = classify_replacements(df)
    assert out.iloc[0]["replacement_class"] == "size_reduction"


def test_at_touch_flagged_best_quote():
    df = pd.DataFrame([_row("B", 3.00, 3.00, 5, 8, 3.00, 3.02)])   # old_price == best_bid
    out = classify_replacements(df)
    assert out.iloc[0]["book_location"] == "best_quote"


def test_away_from_touch_flagged_deeper_book():
    df = pd.DataFrame([_row("B", 2.98, 2.98, 5, 8, 3.00, 3.02)])   # old_price != best_bid
    out = classify_replacements(df)
    assert out.iloc[0]["book_location"] == "deeper_book"


def test_missing_best_quote_defaults_deeper_book():
    df = pd.DataFrame([_row("B", 3.00, 3.00, 5, 8, float("nan"), 3.02)])
    out = classify_replacements(df)
    assert out.iloc[0]["book_location"] == "deeper_book"
