"""Tests for the gate-closure widening metrics against spread paths with known shape."""

import numpy as np
import pandas as pd

from market_microstructure.orderbook.book_metrics import gate_closure_widening

DELIVERY = pd.Timestamp("2026-06-17 17:00:00", tz="UTC")


def _frame(spread_of_minutes, session_hours=8.0, freq="10s"):
    """Spread series over the session; spread_of_minutes(m) gives the spread
    m minutes before delivery."""
    start = DELIVERY - pd.Timedelta(hours=session_hours)
    ts = pd.date_range(start, DELIVERY, freq=freq, tz="UTC", inclusive="left")
    m = (DELIVERY - ts).total_seconds() / 60.0
    return pd.DataFrame({"ts": ts, "spread": [spread_of_minutes(x) for x in m]})


def test_step_widening_at_gate_detected():
    # spread 1.0 until the cross-zonal gate (D-60m), 3.0 after it
    f = _frame(lambda m: 1.0 if m > 60 else 3.0)
    r = gate_closure_widening(f, DELIVERY)
    assert np.isclose(r["gate_widening_ratio"], 3.0)
    assert np.isclose(r["terminal_widening"], 3.0)   # baseline window is pre-gate


def test_monotone_tightening_gives_ratio_below_one():
    # classical Balardy shape: spread declines toward delivery, no reversal
    f = _frame(lambda m: 0.1 + 0.01 * m)
    r = gate_closure_widening(f, DELIVERY)
    assert r["gate_widening_ratio"] < 1.0
    assert r["terminal_widening"] < 1.0


def test_crossed_spreads_are_excluded():
    f = _frame(lambda m: 1.0 if m > 60 else 3.0)
    crossed = f.iloc[:50].assign(spread=-1.0)          # inject crossed snapshots
    r_clean = gate_closure_widening(f, DELIVERY)
    r_dirty = gate_closure_widening(pd.concat([f, crossed]), DELIVERY)
    assert np.isclose(r_dirty["gate_widening_ratio"], r_clean["gate_widening_ratio"])


def test_sparse_window_yields_nan_not_noise():
    # session opens only 40 minutes before delivery: pre-gate window is empty
    f = _frame(lambda m: 1.0, session_hours=40 / 60)
    r = gate_closure_widening(f, DELIVERY)
    assert np.isnan(r["gate_widening_ratio"])
    assert r["n_pre_gate"] == 0


def test_local_close_offset_moves_terminal_window():
    # spread jumps only inside D-30..D-5; a 5-min close sees it, a 30-min close cannot
    f = _frame(lambda m: 5.0 if m <= 30 else 1.0)
    r5 = gate_closure_widening(f, DELIVERY, local_close_minutes=5)
    assert np.isclose(r5["median_spread_terminal"], 5.0)
    assert np.isclose(r5["terminal_widening"], 5.0)
