"""Synthetic two-zone market with a KNOWN coupling process.

Purpose: a controlled world where the true coupled/decoupled state is known by
construction, so the feature layer and any detector can be proven to recover
ground truth before they touch real labels or real books.

Coupled regime:   both mids share a large common factor (high return corr);
                  the log-price gap mean-reverts toward ~0; depths similar.
Decoupled regime: independent walks; the gap drifts; zone A's depth collapses
                  (the 'liquidity vanishes' signature) and its volatility rises.

Regime switches follow a two-state Markov chain with configurable persistence.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def simulate(n: int = 20000, seed: int = 0, freq: str = "60s",
             p_stay_coupled: float = 0.995, p_stay_decoupled: float = 0.98,
             start: str = "2026-01-05 08:00:00") -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Returns (zone_a, zone_b, true_state). true_state: 1 = decoupled."""
    rng = np.random.default_rng(seed)
    state = np.zeros(n, dtype=int)
    for t in range(1, n):
        if state[t-1] == 0:
            state[t] = 0 if rng.random() < p_stay_coupled else 1
        else:
            state[t] = 1 if rng.random() < p_stay_decoupled else 0

    la = np.zeros(n); lb = np.zeros(n)
    la[0] = np.log(60.0); lb[0] = np.log(60.0)
    depth_a = np.zeros(n); depth_b = np.zeros(n)
    for t in range(1, n):
        if state[t] == 0:  # coupled
            common = rng.standard_normal() * 0.0020
            gap = la[t-1] - lb[t-1]
            la[t] = la[t-1] + common - 0.15 * gap / 2 + rng.standard_normal() * 0.0006
            lb[t] = lb[t-1] + common + 0.15 * gap / 2 + rng.standard_normal() * 0.0006
            depth_a[t] = 12 + rng.integers(0, 12)
            depth_b[t] = 12 + rng.integers(0, 12)
        else:              # decoupled
            la[t] = la[t-1] + 0.0003 + rng.standard_normal() * 0.0026
            lb[t] = lb[t-1] + rng.standard_normal() * 0.0016
            depth_a[t] = 6 + rng.integers(0, 12)    # thinner, but OVERLAPS coupled
            depth_b[t] = 12 + rng.integers(0, 12)
    depth_a[0], depth_b[0] = 25, 25

    ts = pd.date_range(start, periods=n, freq=freq, tz="UTC")
    def frame(lp, depth, tick):
        mid = np.exp(lp)
        return pd.DataFrame({
            "ts": ts, "mid": mid, "spread": tick * (1 + (depth < 8).astype(float)),
            "bid_sz_1": depth // 2 + 1, "ask_sz_1": depth - depth // 2 + 1,
        })
    zone_a = frame(la, depth_a, 0.05)
    zone_b = frame(lb, depth_b, 0.05)
    true_state = pd.Series(state, index=ts, name="decoupled")
    return zone_a, zone_b, true_state
