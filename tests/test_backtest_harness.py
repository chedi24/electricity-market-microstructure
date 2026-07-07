"""Backtest-harness tests: causality, cost accounting, and report shape."""

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from market_microstructure.analysis.backtest_harness import (
    BacktestConfig, benchmark_pair_hold, report, walk_forward,
)
from market_microstructure.analysis.two_zone_sim import simulate


def _cfg():
    return BacktestConfig(
        freq="60s", feature_window=60,
        train_periods=1200, refit_every=400,
        p_decouple_threshold=0.5, hedge_fee_per_mwh=0.045,
    )


def test_walk_forward_produces_expected_shape():
    za, zb, state = simulate(n=6000, seed=1)
    bt = walk_forward(za, zb, state, _cfg())
    expected = {"p_decouple", "p_long_a", "pos_a", "pos_b",
                "gross_pnl", "cost", "net_pnl"}
    assert expected <= set(bt.columns)
    assert len(bt) > 0
    # net = gross - cost (up to float noise)
    err = (bt["gross_pnl"] - bt["cost"] - bt["net_pnl"]).abs().max()
    assert err < 1e-9


def test_no_look_ahead_in_features_or_positions():
    """Perturbing a LATE observation must not change any strictly-earlier
    position. This proves the walk-forward + causal features preserve causality."""
    za, zb, state = simulate(n=6000, seed=2)
    bt1 = walk_forward(za, zb, state, _cfg())
    za2 = za.copy()
    za2.loc[za2.index[-1], "mid"] *= 1.5   # perturb only the LAST observation
    bt2 = walk_forward(za2, zb, state, _cfg())
    common = bt1.index.intersection(bt2.index)[:-1]   # all rows except the very last
    pd.testing.assert_series_equal(
        bt1.loc[common, "pos_a"], bt2.loc[common, "pos_a"], check_names=False)


def test_costs_are_positive_when_turnover_happens():
    za, zb, state = simulate(n=6000, seed=3)
    bt = walk_forward(za, zb, state, _cfg())
    turnover_rows = bt["pos_a"].diff().abs() > 0
    if turnover_rows.any():
        assert (bt.loc[turnover_rows, "cost"] > 0).all()
    # flat rows (no position, no change) should have zero cost
    flat_rows = (bt["pos_a"] == 0) & (bt["pos_a"].diff().fillna(0) == 0)
    if flat_rows.any():
        assert (bt.loc[flat_rows, "cost"] == 0).all()


def test_report_metrics_are_finite_and_consistent():
    za, zb, state = simulate(n=6000, seed=4)
    bt = walk_forward(za, zb, state, _cfg())
    rep = report(bt, periods_per_year=525_600.0)
    # spot-check: cum PnL matches sum of net_pnl
    assert np.isclose(rep["cum_pnl_eur_per_mwh"], float(bt["net_pnl"].sum()), atol=1e-3)
    # spot-check: gross = net + cost
    assert np.isclose(rep["gross_pnl"], rep["cum_pnl_eur_per_mwh"] + rep["cost_paid"],
                      atol=1e-3)
    # metrics finite when there is any activity
    if rep["n_active_periods"] > 30:
        assert np.isfinite(rep["sharpe"])
    assert 0.0 <= rep["time_in_market"] <= 1.0


def test_direction_confidence_band_reduces_turnover():
    """Widening the neutral band around 0.5 on the direction head must not
    increase turnovers (skipping near-tie bets can only cut trades, not add)."""
    za, zb, state = simulate(n=6000, seed=6)
    base = _cfg()
    tuned = _cfg(); tuned.direction_confidence = 0.15
    n0 = int((walk_forward(za, zb, state, base)["pos_a"].diff().abs() > 0).sum())
    n1 = int((walk_forward(za, zb, state, tuned)["pos_a"].diff().abs() > 0).sum())
    assert n1 <= n0


def test_min_hold_locks_position_for_at_least_n_periods():
    """With min_hold=15, no non-flat position is reversed within 15 periods."""
    za, zb, state = simulate(n=6000, seed=7)
    cfg = _cfg(); cfg.min_hold_periods = 15
    bt = walk_forward(za, zb, state, cfg)
    pos = bt["pos_a"].to_numpy()
    change_idx = np.flatnonzero(np.diff(pos) != 0)
    # any consecutive change indices must be >= min_hold apart, UNLESS the earlier
    # change was into flat (0) — a flat->non-flat opening is a fresh entry.
    for a, b in zip(change_idx[:-1], change_idx[1:]):
        prior_state = pos[a + 1]           # position that got locked in at a
        if prior_state != 0.0:
            assert b - a >= cfg.min_hold_periods


def test_benchmark_matches_simple_pair_pnl():
    za, zb, state = simulate(n=6000, seed=5)
    bt = walk_forward(za, zb, state, _cfg())
    bench = benchmark_pair_hold(bt)
    # gross benchmark PnL = r_a - r_b, summed
    gross = float((bt["ret_a_fwd"] - bt["ret_b_fwd"]).sum())
    net = float(bench.sum())
    # net differs from gross only by the one-turn cost at inception
    assert gross - net > 0                # cost was charged
    assert gross - net < 1.0              # and it's small (single turnover)
