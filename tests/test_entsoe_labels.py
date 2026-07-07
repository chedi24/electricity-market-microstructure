"""Tests for the coupling labels (price-based primary, NTC secondary)."""

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from market_microstructure.data.entsoe_labels import (
    compute_labels, compute_price_labels, label_summary)


def _hourly(vals, start="2026-01-01"):
    idx = pd.date_range(start, periods=len(vals), freq="1h", tz="UTC")
    return pd.Series(vals, index=idx, dtype=float)


# ---- price-based labels (PRIMARY, used for FR-DE_LU / flow-based borders) ----

def test_price_divergence_labelled_decoupled():
    # equal prices -> coupled; a >1 EUR spread -> decoupled.
    p_fr = _hourly([50.0, 50.0, 60.0, 50.0])
    p_de = _hourly([50.0, 50.4, 50.0, 30.0])   # spreads: 0, 0.4, 10, 20
    lab = compute_price_labels(p_fr, p_de, threshold=1.0)
    assert list(lab["decoupled"].astype(bool)) == [False, False, True, True]


def test_price_label_is_symmetric_in_sign():
    # DE above FR must decouple just as FR above DE does.
    p_fr = _hourly([40.0, 40.0])
    p_de = _hourly([45.0, 35.0])               # spread -5 then +5
    lab = compute_price_labels(p_fr, p_de, threshold=1.0)
    assert list(lab["decoupled"].astype(bool)) == [True, True]
    assert list(lab["abs_spread"]) == [5.0, 5.0]


def test_price_label_threshold_boundary():
    # exactly at threshold is NOT decoupled (strict > ); just above is.
    p_fr = _hourly([50.0, 50.0])
    p_de = _hourly([51.0, 51.01])
    lab = compute_price_labels(p_fr, p_de, threshold=1.0)
    assert list(lab["decoupled"].astype(bool)) == [False, True]


def test_price_label_missing_price_gives_nan():
    p_fr = _hourly([50.0, np.nan])
    p_de = _hourly([40.0, 40.0])
    lab = compute_price_labels(p_fr, p_de, threshold=1.0)
    assert bool(lab["decoupled"].iloc[0]) is True
    assert lab["decoupled"].iloc[1] is pd.NA


def test_price_summary_reports_abs_spread():
    p_fr = _hourly([50.0, 60.0, 60.0, 50.0])
    p_de = _hourly([50.0, 50.0, 50.0, 50.0])   # decoupled in the middle run
    s = label_summary(compute_price_labels(p_fr, p_de, threshold=1.0))
    assert s["frac_decoupled"] == 0.5
    assert s["n_decoupling_episodes"] == 1
    assert "mean_abs_spread_eur" in s


# ---- capacity-based labels (SECONDARY, NTC-allocated borders only) ----


def test_saturated_hours_labelled_decoupled():
    # capacity 1000 both ways; flow hits 1000 FR->DE in hours 2-3.
    flow_fd = _hourly([200, 500, 1000, 1000, 300])
    flow_df = _hourly([100, 100, 0, 0, 100])
    ntc = _hourly([1000] * 5)
    lab = compute_labels(flow_fd, flow_df, ntc, ntc, threshold=0.95)
    assert list(lab["decoupled"].astype(bool)) == [False, False, True, True, False]


def test_threshold_respected():
    flow_fd = _hourly([940, 960])
    flow_df = _hourly([0, 0])
    ntc = _hourly([1000, 1000])
    lab = compute_labels(flow_fd, flow_df, ntc, ntc, threshold=0.95)
    assert list(lab["decoupled"].astype(bool)) == [False, True]


def test_either_direction_can_saturate():
    flow_fd = _hourly([0, 0])
    flow_df = _hourly([0, 990])       # DE->FR saturates in hour 2
    ntc = _hourly([1000, 1000])
    lab = compute_labels(flow_fd, flow_df, ntc, ntc, threshold=0.95)
    assert list(lab["decoupled"].astype(bool)) == [False, True]


def test_missing_capacity_gives_nan_label():
    flow_fd = _hourly([500])
    flow_df = _hourly([500])
    ntc_bad = _hourly([0])            # non-positive capacity both directions
    lab = compute_labels(flow_fd, flow_df, ntc_bad, ntc_bad)
    assert lab["decoupled"].isna().all()


def test_summary_counts_episodes():
    flow_fd = _hourly([0, 1000, 1000, 0, 1000, 0])
    flow_df = _hourly([0] * 6)
    ntc = _hourly([1000] * 6)
    lab = compute_labels(flow_fd, flow_df, ntc, ntc)
    s = label_summary(lab)
    assert s["n_decoupling_episodes"] == 2      # two separate saturated runs
    assert s["frac_decoupled"] == 0.5
