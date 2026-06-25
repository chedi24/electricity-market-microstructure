"""Tests for coupling signals against constructed series with known structure."""

import numpy as np
import pandas as pd

from market_microstructure.analysis import coupling as cp


def _mid_frame(prices, start="2026-05-14 13:00:00", freq="10s"):
    ts = pd.date_range(start, periods=len(prices), freq=freq, tz="UTC")
    return pd.DataFrame({"ts": ts, "mid": prices})


def test_returns_correlation_recovered():
    # Two series sharing a common return component -> positive correlation.
    rng = np.random.default_rng(0)
    n = 3000
    common = rng.standard_normal(n) * 0.001
    ra = common + rng.standard_normal(n) * 0.0003
    rb = common + rng.standard_normal(n) * 0.0003
    pa = 3.0 * np.exp(np.cumsum(ra)); pb = 3.0 * np.exp(np.cumsum(rb))
    ret = cp.aligned_returns(_mid_frame(pa), _mid_frame(pb), freq="10s")
    c = ret["r_a"].corr(ret["r_b"])
    assert 0.7 < c < 0.99            # strong shared component, not spurious 1.0


def test_levels_would_be_spurious_but_returns_are_not():
    # Two independent random walks: returns uncorrelated even though LEVELS trend.
    rng = np.random.default_rng(1)
    n = 4000
    pa = 3.0 * np.exp(np.cumsum(rng.standard_normal(n) * 0.001))
    pb = 5.0 * np.exp(np.cumsum(rng.standard_normal(n) * 0.001))
    ret = cp.aligned_returns(_mid_frame(pa), _mid_frame(pb), freq="10s")
    assert abs(ret["r_a"].corr(ret["r_b"])) < 0.15   # independent -> ~0 on returns


def test_lead_lag_detects_known_leader():
    # b is a delayed copy of a (a leads by 3 steps) -> peak at lag +3.
    rng = np.random.default_rng(2)
    n = 5000
    ra = rng.standard_normal(n) * 0.001
    rb = np.zeros(n); rb[3:] = ra[:-3]               # b lags a by 3
    pa = 3.0 * np.exp(np.cumsum(ra)); pb = 3.0 * np.exp(np.cumsum(rb))
    ret = cp.aligned_returns(_mid_frame(pa), _mid_frame(pb), freq="10s")
    tbl, summ = cp.lead_lag(ret, max_lag=10)
    assert summ["peak_lag"] == 3
    assert summ["leader"] == "a"


def test_rolling_correlation_runs():
    rng = np.random.default_rng(3)
    n = 2000; common = rng.standard_normal(n) * 0.001
    pa = 3 * np.exp(np.cumsum(common + rng.standard_normal(n) * 0.0002))
    pb = 3 * np.exp(np.cumsum(common + rng.standard_normal(n) * 0.0002))
    ret = cp.aligned_returns(_mid_frame(pa), _mid_frame(pb), freq="10s")
    rc = cp.rolling_return_correlation(ret, window=60)
    assert rc.notna().sum() > 0
    assert rc.dropna().between(-1, 1).all()


def test_empty_safe():
    empty = pd.DataFrame({"ts": pd.to_datetime([], utc=True), "mid": []})
    ret = cp.aligned_returns(empty, empty)
    assert ret.empty
    tbl, summ = cp.lead_lag(ret)
    assert tbl.empty and summ == {}
