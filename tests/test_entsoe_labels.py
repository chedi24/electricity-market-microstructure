"""Tests for the capacity-based coupling labels on constructed data."""

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from market_microstructure.data.entsoe_labels import compute_labels, label_summary


def _hourly(vals, start="2026-01-01"):
    idx = pd.date_range(start, periods=len(vals), freq="1h", tz="UTC")
    return pd.Series(vals, index=idx, dtype=float)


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
