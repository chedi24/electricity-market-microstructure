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
    # Ornstein-Uhlenbeck-like mean-reverting spread; fading it should make
    # positive GROSS pnl out-of-sample.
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
    assert r["gross_pnl"] > 0


def test_gate_reduces_time_in_market():
    rng = np.random.default_rng(1)
    n = 4000
    s = np.cumsum(rng.standard_normal(n) * 0.01)
    la = np.cumsum(rng.standard_normal(n) * 0.0001) + s / 2
    lb = la - s
    a, b = _frame(la, lb)
    j = cz.build_spread(a, b)
    ungated = cz.backtest(j, 1.0, 50, 50, None, 0.0, 0.5)
    gated = cz.backtest(j, 1.0, 50, 50, 0.5, 0.0, 0.5)
    assert gated["time_in_market"] <= ungated["time_in_market"] + 1e-9


def test_gate_skill_detects_real_skill():
    # Two log-prices share a large common random-walk factor (high return corr)
    # when coupled, and are independent walks when decoupled. The spread
    # mean-reverts while coupled and trends while decoupled, so fading it earns
    # on coupled (gate-on) bars and loses on decoupled (gate-off) bars.
    rng = np.random.default_rng(3)
    n = 12000
    la = np.zeros(n); lb = np.zeros(n); common = 0.0; w = 0.0
    for t in range(1, n):
        coupled = (t % 3000) < 1500
        if coupled:
            common += rng.standard_normal() * 0.01            # large shared factor
            w = 0.8 * w + rng.standard_normal() * 0.002       # mean-reverting spread
            la[t] = common + w / 2; lb[t] = common - w / 2    # both track common -> high corr
        else:
            la[t] = la[t-1] + rng.standard_normal() * 0.01    # independent walk
            lb[t] = lb[t-1] - 0.004 + rng.standard_normal() * 0.01  # independent + drift
            common = la[t]                                    # carry common forward
    a, b = _frame(la, lb)
    j = cz.build_spread(a, b)
    r = cz.gate_skill(j, z_entry=1.0, z_window=50, corr_window=50,
                      gate_threshold=0.3, cost_per_trade=0.0, test_start_frac=0.0)
    assert r["n_gate_on"] > 30 and r["n_gate_off"] > 30   # both regimes present
    assert r["mean_pnl_gate_on"] > r["mean_pnl_gate_off"]  # gate keeps the better bars
