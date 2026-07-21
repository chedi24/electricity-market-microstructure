"""Tests for baseline-vs-replacement feature comparison."""

import numpy as np
import pandas as pd

from market_microstructure.analysis.feature_comparison import (
    build_replacement_features, compare_feature_sets,
)


def test_build_replacement_features_aggregates_class_imbalance():
    ts = pd.date_range("2026-06-17 13:00:00", periods=6, freq="10s", tz="UTC")
    reps = pd.DataFrame({
        "contract_id": [1] * 6,
        "ts": ts,
        "replacement_class": ["quote_improvement", "quote_improvement", "quote_withdrawal",
                              "size_increase", "size_reduction", "quote_improvement"],
        "book_location": ["best_quote", "deeper_book", "best_quote",
                          "best_quote", "deeper_book", "best_quote"],
        "old_size": [5, 5, 5, 5, 5, 5],
        "new_size": [6, 6, 4, 8, 3, 6],
    })
    feats = build_replacement_features(reps, freq="60s")
    assert len(feats) == 1
    row = feats.iloc[0]
    assert row["repl_n_events"] == 6
    assert np.isclose(row["repl_net_class_imbalance"], 2 / 6)   # 3 improvements, 1 withdrawal
    assert np.isclose(row["repl_best_quote_share"], 4 / 6)      # 4 of 6 at best quote


def test_build_replacement_features_separates_time_buckets():
    reps = pd.DataFrame({
        "contract_id": [1, 1],
        "ts": pd.to_datetime(["2026-06-17 13:00:00", "2026-06-17 13:05:00"], utc=True),
        "replacement_class": ["quote_improvement", "quote_withdrawal"],
        "book_location": ["best_quote", "best_quote"],
        "old_size": [5, 5], "new_size": [6, 4],
    })
    feats = build_replacement_features(reps, freq="60s")
    assert len(feats) == 2


def test_incremental_feature_with_genuine_signal_improves_fit():
    rng = np.random.default_rng(0)
    rows = []
    for d in range(20):
        for _ in range(50):
            x = rng.standard_normal()      # baseline: weak signal
            z = rng.standard_normal()      # incremental: strong signal
            y = 0.1 * x + 0.8 * z + rng.standard_normal() * 0.1
            rows.append({"product_id": "P", "delivery_date": d, "x": x, "z": z, "y": y})
    df = pd.DataFrame(rows)
    cmp = compare_feature_sets(df, "y", baseline_cols=["x"], incremental_cols=["z"],
                               min_train_dates=8, min_train_rows=50)
    pooled = cmp[cmp["product_id"] == "ALL_POOLED"].iloc[0]
    assert pooled["delta_correlation"] > 0.2
    assert pooled["delta_mse"] < 0


def test_incremental_pure_noise_does_not_improve_fit():
    rng = np.random.default_rng(1)
    rows = []
    for d in range(20):
        for _ in range(50):
            x = rng.standard_normal()
            y = 0.8 * x + rng.standard_normal() * 0.2
            z = rng.standard_normal()      # unrelated to y
            rows.append({"product_id": "P", "delivery_date": d, "x": x, "z": z, "y": y})
    df = pd.DataFrame(rows)
    cmp = compare_feature_sets(df, "y", baseline_cols=["x"], incremental_cols=["z"],
                               min_train_dates=8, min_train_rows=50)
    pooled = cmp[cmp["product_id"] == "ALL_POOLED"].iloc[0]
    assert abs(pooled["delta_correlation"]) < 0.15
