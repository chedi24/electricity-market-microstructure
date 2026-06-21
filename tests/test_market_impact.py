"""Tests for market-impact measures against constructed data with known structure."""

import numpy as np
import pandas as pd

from market_microstructure.analysis import market_impact as mi


def _mid_series(n=2000, start="2026-05-14 13:00:00"):
    ts = pd.date_range(start, periods=n, freq="1s", tz="UTC")
    return pd.DataFrame({"ts": ts, "mid": 3.0 + np.zeros(n)})


def test_aggressor_sign():
    s = mi.aggressor_sign(pd.Series(["B", "A", "N", "B"]))
    assert list(s.dropna()) == [1.0, -1.0, 1.0]


def test_buy_moves_price_up_positive_impact():
    # Construct mid that steps up by 0.01 right after a buy at t=10s.
    mid = _mid_series()
    mid.loc[mid["ts"] >= mid["ts"].iloc[11], "mid"] = 3.01
    trades = pd.DataFrame({
        "ts_event": [mid["ts"].iloc[10]],
        "side": ["B"], "size": [5], "symbol": ["X"],
    })
    pt = mi.per_trade_impact(trades, mid, horizon_s=1.0)
    assert len(pt) == 1
    assert pt.iloc[0]["impact"] > 0          # buy followed by up-move => positive impact


def test_sell_impact_sign():
    mid = _mid_series()
    mid.loc[mid["ts"] >= mid["ts"].iloc[11], "mid"] = 2.99  # price falls after sell
    trades = pd.DataFrame({
        "ts_event": [mid["ts"].iloc[10]], "side": ["A"], "size": [5], "symbol": ["X"]})
    pt = mi.per_trade_impact(trades, mid, horizon_s=1.0)
    # sell (sign -1) * (down move, negative) => positive impact
    assert pt.iloc[0]["impact"] > 0


def test_impact_exponent_recovers_known_power_law():
    # Build trades whose impact follows impact = c * size**0.5 by construction,
    # via a mid that jumps by that amount one second after each trade.
    rng = np.random.default_rng(0)
    n = 4000
    base = pd.Timestamp("2026-05-14 13:00:00", tz="UTC")
    sizes = rng.integers(1, 50, n)
    times = [base + pd.Timedelta(seconds=2 * i) for i in range(n)]
    mids_ts, mids_v = [], []
    cur = 3.0
    for i in range(n):
        mids_ts.append(times[i]); mids_v.append(cur)            # mid before trade
        cur = cur + 0.0005 * sizes[i] ** 0.5                    # up-move ~ size**0.5
        mids_ts.append(times[i] + pd.Timedelta(seconds=1)); mids_v.append(cur)
    mid = pd.DataFrame({"ts": mids_ts, "mid": mids_v})
    trades = pd.DataFrame({"ts_event": times, "side": "B", "size": sizes, "symbol": "X"})
    pt = mi.per_trade_impact(trades, mid, horizon_s=1.0)
    table, fit = mi.impact_vs_size(pt, n_bins=15)
    assert fit
    assert 0.35 < fit["lambda"] < 0.65        # recovers ~0.5


def test_response_function_runs():
    mid = _mid_series()
    sub = mid["ts"].iloc[::50].reset_index(drop=True)
    side = pd.Series(["B", "A"]).repeat(len(sub)).iloc[:len(sub)].reset_index(drop=True)
    trades = pd.DataFrame({"ts_event": sub, "side": side, "size": 3, "symbol": "X"})
    resp = mi.response_function(trades, mid, lags_s=(1, 5, 10))
    assert set(resp["lag_s"]) <= {1, 5, 10}
    assert (resp["n"] > 0).all()
