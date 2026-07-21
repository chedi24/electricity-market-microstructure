"""Tests for the conservative executable-price backtest."""

import numpy as np
import pandas as pd

from market_microstructure.analysis.executable_backtest import (
    _walk_book, executable_report, simulate_execution,
)


def _flat_book(ts, mid, spread=0.02, bid_sz=(10.0, 10.0), ask_sz=(10.0, 10.0)):
    half = spread / 2
    row = {"ts": ts, "mid": mid}
    for i, sz in enumerate(bid_sz, 1):
        row[f"bid_px_{i}"] = mid - half - (i - 1) * 0.01
        row[f"bid_sz_{i}"] = sz
    for i, sz in enumerate(ask_sz, 1):
        row[f"ask_px_{i}"] = mid + half + (i - 1) * 0.01
        row[f"ask_sz_{i}"] = sz
    return row


# --- _walk_book -----------------------------------------------------------

def test_walk_book_fills_within_top_level():
    avg, filled = _walk_book(np.array([3.02, 3.03]), np.array([10.0, 10.0]), 5.0)
    assert np.isclose(avg, 3.02)
    assert np.isclose(filled, 5.0)


def test_walk_book_walks_into_second_level():
    avg, filled = _walk_book(np.array([3.02, 3.03]), np.array([4.0, 10.0]), 6.0)
    assert np.isclose(avg, (4 * 3.02 + 2 * 3.03) / 6)
    assert np.isclose(filled, 6.0)


def test_walk_book_insufficient_depth_partial_fill():
    avg, filled = _walk_book(np.array([3.02, 3.03]), np.array([2.0, 3.0]), 10.0)
    assert np.isclose(filled, 5.0)
    assert np.isfinite(avg)


def test_walk_book_zero_depth_returns_nan():
    avg, filled = _walk_book(np.array([np.nan, np.nan]), np.array([0.0, 0.0]), 5.0)
    assert np.isnan(avg)
    assert filled == 0.0


# --- simulate_execution -----------------------------------------------------

def test_latency_uses_book_state_at_execution_not_signal_time():
    ts = pd.date_range("2026-06-17 13:00:00", periods=5, freq="1s", tz="UTC")
    rows = [_flat_book(ts[0], 3.00), _flat_book(ts[1], 3.00),
           _flat_book(ts[2], 3.00, spread=0.20),   # wider book 1s later
           _flat_book(ts[3], 3.00), _flat_book(ts[4], 3.00)]
    samples = pd.DataFrame(rows)
    position = pd.Series([0.0, 1.0, 1.0, 1.0, 1.0])

    sim = simulate_execution(samples, position, trade_size=5.0, latency_s=1.0,
                             fee_per_mwh=0.0, levels=2, min_fill_frac=0.5)
    assert sim.loc[1, "position"] == 0.0        # not yet executed at signal time
    assert sim.loc[2, "position"] == 1.0        # executed 1s later
    assert sim.loc[2, "cost"] > 0.05            # reflects the WIDER book, not the tight one


def test_holding_long_while_mid_rises_gives_positive_gross_pnl():
    ts = pd.date_range("2026-06-17 13:00:00", periods=4, freq="1s", tz="UTC")
    mids = [3.00, 3.00, 3.01, 3.02]
    samples = pd.DataFrame([_flat_book(t, m) for t, m in zip(ts, mids)])
    position = pd.Series([1.0, 1.0, 1.0, 1.0])
    sim = simulate_execution(samples, position, trade_size=5.0, latency_s=0.0,
                             fee_per_mwh=0.0, levels=2, min_fill_frac=0.5)
    assert sim["gross_pnl"].sum() > 0


def test_capacity_constraint_skips_thin_fill():
    ts = pd.date_range("2026-06-17 13:00:00", periods=2, freq="1s", tz="UTC")
    samples = pd.DataFrame([_flat_book(ts[0], 3.00, ask_sz=(1.0, 1.0)),
                           _flat_book(ts[1], 3.00, ask_sz=(1.0, 1.0))])
    position = pd.Series([0.0, 1.0])
    sim = simulate_execution(samples, position, trade_size=100.0, latency_s=0.0,
                             fee_per_mwh=0.0, levels=2, min_fill_frac=0.5)
    assert sim.loc[1, "position"] == 0.0
    assert bool(sim.loc[1, "capacity_constrained"])


def test_fee_applied_even_with_zero_spread():
    ts = pd.date_range("2026-06-17 13:00:00", periods=2, freq="1s", tz="UTC")
    samples = pd.DataFrame([_flat_book(ts[0], 3.00, spread=0.0),
                           _flat_book(ts[1], 3.00, spread=0.0)])
    position = pd.Series([0.0, 1.0])
    sim = simulate_execution(samples, position, trade_size=5.0, latency_s=0.0,
                             fee_per_mwh=0.10, levels=2, min_fill_frac=0.5)
    assert np.isclose(sim.loc[1, "cost"], 0.10 * 5.0)


# --- executable_report -------------------------------------------------------

def test_executable_report_positive_sharpe_recommends_pilot():
    sim = pd.DataFrame({
        "position": [1.0] * 10, "cost": [0.0] * 10, "net_pnl": [0.02] * 10,
        "filled_frac": [1.0] + [np.nan] * 9, "capacity_constrained": [False] * 10,
    })
    r = executable_report(sim, periods_per_year=525_600.0)
    assert "pilot" in r["recommendation"].lower()


def test_executable_report_negative_pnl_recommends_against():
    sim = pd.DataFrame({
        "position": [1.0] * 10, "cost": [0.0] * 10, "net_pnl": [-0.02] * 10,
        "filled_frac": [1.0] + [np.nan] * 9, "capacity_constrained": [False] * 10,
    })
    r = executable_report(sim, periods_per_year=525_600.0)
    assert "do not trade" in r["recommendation"].lower()


def test_executable_report_empty_sim():
    sim = pd.DataFrame({"position": [], "cost": [], "net_pnl": [],
                        "filled_frac": [], "capacity_constrained": []})
    r = executable_report(sim, periods_per_year=525_600.0)
    assert r["n_periods"] == 0
