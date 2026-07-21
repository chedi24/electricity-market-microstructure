"""Tests for abnormal replacement-impact estimation."""

import numpy as np
import pandas as pd

from market_microstructure.analysis.replacement_impact import (
    abnormal_impact, add_ttd_bucket, impact_summary_by_class,
)


def test_ttd_bucket_is_per_contract():
    # two contracts with very different ttd ranges; bucketing must not mix them
    df = pd.DataFrame({
        "contract_id": ["A"] * 20 + ["B"] * 20,
        "seconds_to_delivery": list(range(20)) + list(range(10000, 10020)),
    })
    out = add_ttd_bucket(df, n_buckets=4)
    assert out.loc[out["contract_id"] == "A", "ttd_bucket"].nunique() == 4
    assert out.loc[out["contract_id"] == "B", "ttd_bucket"].nunique() == 4


def test_ttd_bucket_falls_back_on_too_few_unique_values():
    df = pd.DataFrame({"contract_id": ["A"] * 5, "seconds_to_delivery": [100] * 5})
    out = add_ttd_bucket(df, n_buckets=10)
    assert (out["ttd_bucket"] == 0).all()


def test_abnormal_impact_removes_generic_drift():
    # every event in this (contract, bucket) drifts by +0.10 regardless of
    # replacement type; one event ALSO carries a genuine +0.05 extra impact.
    df = pd.DataFrame({
        "contract_id": ["A"] * 4,
        "seconds_to_delivery": [100, 100, 100, 100],
        "fwd_mid_change_10": [0.10, 0.10, 0.10, 0.15],
    })
    out = abnormal_impact(df, ["fwd_mid_change_10"], n_buckets=1)
    # generic drift (mean 0.1125) is removed; the abnormal event stands out
    assert out["abnormal_fwd_mid_change_10"].idxmax() == 3
    assert np.isclose(out["abnormal_fwd_mid_change_10"].sum(), 0.0, atol=1e-9)


def test_abnormal_impact_is_contract_specific():
    # contract A drifts +0.10, contract B drifts -0.10; without contract
    # grouping the pooled mean would distort both.
    df = pd.DataFrame({
        "contract_id": ["A", "A", "B", "B"],
        "seconds_to_delivery": [50, 50, 50, 50],
        "fwd_mid_change_5": [0.10, 0.10, -0.10, -0.10],
    })
    out = abnormal_impact(df, ["fwd_mid_change_5"], n_buckets=1)
    assert np.allclose(out["abnormal_fwd_mid_change_5"], 0.0, atol=1e-9)


def test_impact_summary_groups_correctly():
    df = pd.DataFrame({
        "replacement_class": ["quote_improvement", "quote_improvement", "size_reduction"],
        "book_location": ["best_quote", "best_quote", "deeper_book"],
        "side": ["A", "A", "B"],
        "abnormal_fwd_mid_change_10": [0.02, 0.04, -0.01],
    })
    out = impact_summary_by_class(df, ["abnormal_fwd_mid_change_10"])
    row = out[(out["replacement_class"] == "quote_improvement")].iloc[0]
    assert row["n"] == 2
    assert np.isclose(row["abnormal_fwd_mid_change_10_mean"], 0.03)
    assert np.isclose(row["abnormal_fwd_mid_change_10_median"], 0.03)
