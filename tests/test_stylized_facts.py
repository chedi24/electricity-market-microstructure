"""Tests for the stylized-facts module against series with known properties."""
import numpy as np
import pandas as pd
from market_microstructure.analysis import stylized_facts as sf


def test_acf_white_noise_near_zero():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(20000)
    a = sf.acf(x, max_lag=20)
    assert np.nanmax(np.abs(a)) < 5 * (1.96 / np.sqrt(len(x)))


def test_acf_ar1_positive_decaying():
    rng = np.random.default_rng(1)
    n = 20000; phi = 0.6; x = np.zeros(n); e = rng.standard_normal(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    a = sf.acf(x, max_lag=5)
    assert a[0] > 0.4 and a[0] > a[1] > a[2]


def test_volatility_clustering_detected():
    rng = np.random.default_rng(2)
    n = 40000; logvol = np.zeros(n); e = rng.standard_normal(n)
    for t in range(1, n):
        logvol[t] = 0.98 * logvol[t - 1] + 0.2 * e[t]
    r = rng.standard_normal(n) * np.exp(logvol)
    facts = sf.return_facts(pd.Series(r), max_lag=20)
    assert abs(np.nanmean(facts["acf_returns"])) < 0.05
    assert facts["acf_abs_returns"][0] > 0.1


def test_heavy_tails_kurtosis_positive():
    rng = np.random.default_rng(3)
    t = rng.standard_t(df=3, size=20000)
    facts = sf.return_facts(pd.Series(t))
    assert facts["excess_kurtosis"] > 1.0 and facts["hill_alpha"] > 1.0


def test_aggregational_gaussianity_table():
    rng = np.random.default_rng(4)
    price = 100 * np.exp(np.cumsum(rng.standard_normal(5000) * 0.001))
    agg = sf.aggregational_gaussianity(pd.Series(price), horizons=(1, 5, 20))
    assert set(agg["horizon"]) == {1, 5, 20} and (agg["n"] > 0).all()


def test_sign_autocorrelation_runs():
    s = pd.Series(["B", "B", "A", "B", "A", "A", "B"] * 100)
    a = sf.sign_autocorrelation(s, max_lag=10)
    assert len(a) == 10 and np.isfinite(a[0])


def test_empty_returns_safe():
    assert sf.return_facts(pd.Series([], dtype=float))["n"] == 0
