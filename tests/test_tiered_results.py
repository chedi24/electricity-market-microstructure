"""Tests for per-quality-tier headline statistics."""

import numpy as np
import pandas as pd
import pytest

from market_microstructure.analysis.tiered_results import (
    compare_tiers, join_tier, tier_summary,
)


def _tiers():
    return pd.DataFrame({
        "contract_id": [1, 2, 3, 4],
        "quality_tier": ["good", "good", "usable", "rejected"],
    })


def test_join_tier_merges_correctly():
    results = pd.DataFrame({"contract_id": [1, 2, 3, 4], "median_spread": [1.0, 1.2, 2.0, 5.0]})
    out = join_tier(results, _tiers())
    assert list(out["quality_tier"]) == ["good", "good", "usable", "rejected"]


def test_join_tier_missing_contract_gets_nan_tier():
    results = pd.DataFrame({"contract_id": [1, 99], "median_spread": [1.0, 3.0]})
    out = join_tier(results, _tiers())
    assert out.loc[out["contract_id"] == 99, "quality_tier"].isna().all()


def test_join_tier_missing_id_column_raises():
    results = pd.DataFrame({"symbol": [1, 2]})
    with pytest.raises(KeyError):
        join_tier(results, _tiers())


def test_tier_summary_auto_detects_numeric_metrics():
    results = pd.DataFrame({
        "contract_id": [1, 2, 3, 4],
        "median_spread": [1.0, 1.2, 2.0, 5.0],
        "oos_correlation": [0.1, 0.2, 0.0, -0.3],
    })
    df = join_tier(results, _tiers())
    s = tier_summary(df)
    spread_good = s[(s["metric"] == "median_spread") & (s["quality_tier"] == "good")].iloc[0]
    assert np.isclose(spread_good["median"], 1.1)
    assert spread_good["n"] == 2
    # every (tier, metric) combination present: 3 tiers x 2 metrics = 6 rows
    assert len(s) == 6


def test_tier_summary_respects_explicit_metric_cols():
    results = pd.DataFrame({
        "contract_id": [1, 2],
        "median_spread": [1.0, 1.2],
        "ignore_me": [99, 100],
    })
    df = join_tier(results, _tiers())
    s = tier_summary(df, metric_cols=["median_spread"])
    assert set(s["metric"]) == {"median_spread"}


def test_tier_summary_fills_absent_tier_with_zero_count():
    # only contract 1 ("good") appears in this particular results table
    results = pd.DataFrame({"contract_id": [1], "median_spread": [1.0]})
    df = join_tier(results, _tiers())
    s = tier_summary(df, metric_cols=["median_spread"])
    rejected_row = s[s["quality_tier"] == "rejected"].iloc[0]
    assert rejected_row["n"] == 0
    assert np.isnan(rejected_row["median"])
    good_row = s[s["quality_tier"] == "good"].iloc[0]
    assert good_row["n"] == 1


def test_tier_summary_excludes_unreconciled_nan_tier():
    results = pd.DataFrame({"contract_id": [1, 999], "median_spread": [1.0, 3.0]})
    df = join_tier(results, _tiers())     # contract 999 has no tier -> NaN
    s = tier_summary(df, metric_cols=["median_spread"])
    assert set(s["quality_tier"]) == {"good", "usable", "rejected"}
    # the NaN-tier contract must not be silently folded into any real tier
    good_row = s[s["quality_tier"] == "good"].iloc[0]
    assert good_row["n"] == 1


def test_compare_tiers_ratio_to_reference():
    results = pd.DataFrame({
        "contract_id": [1, 2, 3, 4],
        "median_spread": [1.0, 1.0, 2.0, 8.0],
    })
    df = join_tier(results, _tiers())
    s = tier_summary(df, metric_cols=["median_spread"])
    c = compare_tiers(s, "median_spread", reference_tier="good")
    good_ratio = c.loc[c["quality_tier"] == "good", "ratio_to_reference"].iloc[0]
    rejected_ratio = c.loc[c["quality_tier"] == "rejected", "ratio_to_reference"].iloc[0]
    assert np.isclose(good_ratio, 1.0)
    assert np.isclose(rejected_ratio, 8.0)


def test_compare_tiers_raises_on_missing_reference():
    results = pd.DataFrame({"contract_id": [3, 4], "median_spread": [2.0, 8.0]})
    df = join_tier(results, _tiers())
    s = tier_summary(df, metric_cols=["median_spread"])
    with pytest.raises(ValueError):
        compare_tiers(s, "median_spread", reference_tier="good")
