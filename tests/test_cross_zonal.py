"""Tests for the cross-zonal strategy: correctness and no-look-ahead."""

import numpy as np
import pandas as pd

from market_microstructure.analysis import cross_zonal as cz


def _frame(la, lb, start="2026-05-14 13:00:00", freq="60s"):
    ts = pd.date_range(start, periods=len(la), freq=freq, tz="UTC")
    return (pd.DataFrame({"ts": ts, "mid": np.exp(la)}),
            pd.DataFrame({"ts": ts, "mid": np.exp(lb)}))


def test_spread_construction():
    a, b = _frame(np.log(np.full(100, 3.0)), np.log(np.full(100, 2.0)))
    j = cz.build_spread(a, b, freq="60s")
    assert np.allclose(j["spread"], np.log(3.0) - np.log(2.0))


def test_zscore_is_causal():
    # z at t must not depend on future values: changing a later point should not
    # change z at an earlier index.
    s = pd.Series(np.sin(np.arange(500) * 0.1))
    z1 = cz.rolling_zscore(s, window=30)
    s2 = s.copy(); s2.iloc[400] += 100.0
    z2 = cz.rolling_zscore(s2, window=30)
    assert np.allclose(z1.iloc[:399].dropna(), z2.iloc[:399].dropna())


def test_mean_reverting_spread_is_profitable_gross():
    # Construct an Ornstein-Uhlenbeck-like mean-reverting spread; the fade
    # strategy should make positive GROSS pnl out-of-sample.
    rng = np.random.default_rng(0)
    n = 6000
    s = np.zeros(n)
    for t in range(1, n):
        s[t] = 0.9 * s[t - 1] + rng.standard_normal() * 0.01
    la = np.cumsum(rng.standard_normal(n) * 0.0001) + s / 2
    lb = la - s
    a, b = _frame(la, lb)
    j = cz.build_spread(a, b)
    r = cz.backtest(j, z_entry=1.0, z_window=50, corr_window=50,
                    gate_threshold=None, cost_per_trade=0.0, test_start_frac=0.5)
    assert r["gross_pnl"] > 0          # fading a mean-reverting spread works gross


def test_gate_reduces_time_in_market():
    rng = np.random.default_rng(1)
    n = 4000
    s = np.cumsum(rng.standard_normal(n) * 0.01)   # random-walk spread (not reverting)
    la = np.cumsum(rng.standard_normal(n) * 0.0001) + s / 2
    lb = la - s
    a, b = _frame(la, lb)
    j = cz.build_spread(a, b)
    ungated = cz.backtest(j, 1.0, 50, 50, None, 0.0, 0.5)
    gated = cz.backtest(j, 1.0, 50, 50, 0.5, 0.0, 0.5)
    # gating can only reduce or equal time in market
    assert gated["time_in_market"] <= ungated["time_in_market"] + 1e-9
