"""End-to-end tests: features, simulator, and detector against known truth."""



import numpy as np
import pandas as pd

from market_microstructure.analysis.coupling_features import compute_features
from market_microstructure.analysis.two_zone_sim import simulate
from market_microstructure.analysis.decoupling_model import (
    fit_logistic, auc, detect, _sigmoid)


def test_auc_perfect_and_random():
    y = np.array([0, 0, 0, 1, 1, 1])
    assert auc(y, np.array([.1, .2, .3, .7, .8, .9])) == 1.0
    rng = np.random.default_rng(0)
    y2 = rng.integers(0, 2, 4000)
    s2 = rng.random(4000)
    assert abs(auc(y2, s2) - 0.5) < 0.03


def test_logistic_recovers_separable_direction():
    rng = np.random.default_rng(1)
    n = 4000
    x = rng.standard_normal(n)
    y = (x + rng.standard_normal(n) * 0.5 > 0).astype(int)
    X = np.column_stack([np.ones(n), x])
    beta = fit_logistic(X, y)
    assert beta[1] > 1.0            # strong positive coefficient recovered
    assert auc(y, _sigmoid(X @ beta)) > 0.85


def test_features_are_causal():
    za, zb, _ = simulate(n=3000, seed=2)
    f1 = compute_features(za, zb, freq="60s", window=30)
    za2 = za.copy()
    za2.loc[za2.index[-1], "mid"] *= 1.5      # perturb the LAST observation
    f2 = compute_features(za2, zb, freq="60s", window=30)
    # all features strictly before the last grid point must be unchanged
    common = f1.index[:-1]
    pd.testing.assert_frame_equal(f1.loc[common], f2.loc[common])


def test_simulator_regimes_are_distinguishable():
    za, zb, state = simulate(n=12000, seed=3)
    f = compute_features(za, zb, freq="60s", window=60)
    s = state.reindex(f.index, method="ffill")
    ok = f["ret_corr"].notna() & s.notna()
    corr_coupled = f.loc[ok & (s == 0), "ret_corr"].mean()
    corr_decoupled = f.loc[ok & (s == 1), "ret_corr"].mean()
    assert corr_coupled > corr_decoupled + 0.2   # regimes visibly differ
    d_c = f.loc[ok & (s == 0), "depth_logratio"].mean()
    d_d = f.loc[ok & (s == 1), "depth_logratio"].mean()
    assert d_c > d_d                              # A's depth collapses when decoupled


def test_detector_recovers_known_state_oos():
    za, zb, state = simulate(n=20000, seed=4)
    f = compute_features(za, zb, freq="60s", window=60)
    res = detect(f, state, test_frac=0.25)
    assert res, "detector returned empty result"
    assert res["auc_out"] > 0.85     # strong OOS detection where truth is known
