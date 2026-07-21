"""Tests for replacement-effect stability across cuts."""

import numpy as np
import pandas as pd

from market_microstructure.analysis.replacement_stability import (
    add_cut_columns, stability_across_cut, stability_summary,
)
from market_microstructure.orderbook.replacement_events import add_distance_from_touch


def test_add_cut_columns_derives_hour_and_quarter_from_manifest():
    df = pd.DataFrame({"contract_id": [1, 1, 2], "old_size": [10, 20, 5], "new_size": [10, 20, 5]})
    manifest = pd.DataFrame({
        "contract_id": [1, 2],
        "delivery_start": pd.to_datetime(["2026-06-17 13:15:00", "2026-06-17 14:45:00"], utc=True),
    })
    out = add_cut_columns(df, manifest=manifest)
    assert list(out["delivery_hour"]) == [13, 13, 14]
    assert list(out["quarter_index"]) == [2, 2, 4]


def test_add_cut_columns_size_and_vol_buckets_present():
    df = pd.DataFrame({
        "old_size": [1, 5, 10, 50], "new_size": [1, 5, 10, 50],
        "realized_vol": [0.001, 0.002, 0.003, 0.004],
    })
    out = add_cut_columns(df, n_size_buckets=2, n_vol_buckets=2)
    assert out["size_bucket"].nunique() == 2
    assert out["vol_regime"].nunique() == 2


def test_distance_from_touch_and_bucket():
    df = pd.DataFrame({
        "side": ["B", "B", "A", "A"],
        "old_price": [3.00, 2.90, 3.02, 3.10],
        "best_bid_before": [3.00, 3.00, 3.00, 3.00],
        "best_ask_before": [3.02, 3.02, 3.02, 3.02],
    })
    d = add_distance_from_touch(df)
    assert np.allclose(d["distance_from_touch"], [0.0, 0.10, 0.0, 0.08])
    out = add_cut_columns(d, n_distance_buckets=2)
    assert out["distance_bucket"].nunique() == 2


def test_stable_effect_has_high_sign_consistency_and_small_range():
    # same-sign effect (~+0.02) across three cuts of the same class
    rows = []
    rng_vals = [0.018, 0.020, 0.022]
    for cut, base in zip(["low", "mid", "high"], rng_vals):
        for _ in range(40):
            rows.append({"cut": cut, "replacement_class": "quote_improvement",
                        "abnormal": base + np.random.default_rng(0).normal(0, 0.001)})
    df = pd.DataFrame(rows)
    tab = stability_across_cut(df, "abnormal", "cut", min_n=30)
    assert (tab["same_sign_as_pooled"]).all()
    summ = stability_summary(tab)
    row = summ.iloc[0]
    assert row["sign_consistency"] == 1.0
    assert row["mean_range"] < 0.01


def test_unstable_effect_flips_sign_across_cuts():
    rows = []
    for cut, base in zip(["low", "mid", "high"], [0.05, -0.05, 0.05]):
        for _ in range(40):
            rows.append({"cut": cut, "replacement_class": "quote_withdrawal",
                        "abnormal": base})
    df = pd.DataFrame(rows)
    tab = stability_across_cut(df, "abnormal", "cut", min_n=30)
    summ = stability_summary(tab)
    row = summ.iloc[0]
    assert row["sign_consistency"] < 1.0
    assert row["mean_range"] > 0.05


def test_min_n_filters_sparse_cut_groups():
    df = pd.DataFrame({
        "cut": ["a"] * 40 + ["b"] * 5,
        "replacement_class": ["X"] * 45,
        "abnormal": [0.01] * 40 + [0.5] * 5,
    })
    tab = stability_across_cut(df, "abnormal", "cut", min_n=30)
    assert set(tab["cut"]) == {"a"}


def test_stability_summary_empty_input_returns_empty():
    empty = pd.DataFrame(columns=["cut", "replacement_class", "mean", "n",
                                  "t_stat", "pooled_mean", "pooled_n", "same_sign_as_pooled"])
    out = stability_summary(empty)
    assert out.empty
