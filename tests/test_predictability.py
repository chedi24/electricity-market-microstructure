"""Tests for the out-of-sample predictability harness."""

import numpy as np
import pandas as pd

from market_microstructure.analysis import predictability as pr


def _frame(n, feat, mid, start="2026-05-14 13:00:00"):
    ts = pd.date_range(start, periods=n, freq="1s", tz="UTC")
    return pd.DataFrame({"ts": ts, "mid": mid, "ofi": feat})


def test_forward_return_is_future_only():
    ts = pd.date_range("2026-05-14 13:00:00", periods=5, freq="1s", tz="UTC")
    mid = pd.Series([100, 101, 102, 103, 104], dtype=float)
    fr = pr.forward_return(mid, pd.Series(ts), horizon_s=1.0)
    # first return uses mid[t+1]/mid[t]; last has no future -> NaN
    assert np.isclose(fr[0], np.log(101/100))
    assert np.isnan(fr[-1])


def test_genuine_signal_survives_oos():
    # Construct feature that genuinely predicts next-step return in BOTH halves.
    rng = np.random.default_rng(0)
    n = 8000
    feat = rng.standard_normal(n)
    step = 0.0005 * np.roll(feat, 1)          # next return depends on prev feature
    step[0] = 0
    mid = 100 * np.exp(np.cumsum(step + rng.standard_normal(n) * 0.0001))
    res = pr.evaluate(_frame(n, feat, mid), horizons=(1,), test_frac=0.25)
    row = res[res["feature"] == "ofi"].iloc[0]
    assert row["ic_in_sample"] > 0.1
    assert row["ic_out_sample"] > 0.1          # survives out-of-sample


def test_spurious_signal_dies_oos():
    # Feature is pure noise, unrelated to returns -> OOS IC ~ 0.
    rng = np.random.default_rng(1)
    n = 8000
    feat = rng.standard_normal(n)
    mid = 100 * np.exp(np.cumsum(rng.standard_normal(n) * 0.0002))
    res = pr.evaluate(_frame(n, feat, mid), horizons=(1,), test_frac=0.25)
    row = res[res["feature"] == "ofi"].iloc[0]
    assert abs(row["ic_out_sample"]) < 0.06    # no real predictive power
