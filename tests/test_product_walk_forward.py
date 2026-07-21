"""Tests for product-aligned, chronological walk-forward across delivery dates."""

import numpy as np
import pandas as pd

from market_microstructure.analysis.product_walk_forward import (
    product_walk_forward, score_walk_forward,
)


def test_no_look_ahead_perturbing_last_date_features():
    rng = np.random.default_rng(0)
    n_dates = 15
    rows = []
    for d in range(n_dates):
        for _ in range(30):
            x = rng.standard_normal()
            y = 0.5 * x + rng.standard_normal() * 0.1
            rows.append({"product_id": "P", "delivery_date": d, "x": x, "y": y})
    df = pd.DataFrame(rows)

    wf1 = product_walk_forward(df, ["x"], "y", min_train_dates=10, min_train_rows=10)

    df2 = df.copy()
    df2.loc[df2["delivery_date"] == n_dates - 1, "x"] *= 100.0   # perturb only the LAST date
    wf2 = product_walk_forward(df2, ["x"], "y", min_train_dates=10, min_train_rows=10)

    earlier1 = wf1["delivery_date"] < n_dates - 1
    earlier2 = wf2["delivery_date"] < n_dates - 1
    pd.testing.assert_series_equal(
        wf1.loc[earlier1, "pred"].reset_index(drop=True),
        wf2.loc[earlier2, "pred"].reset_index(drop=True),
    )


def test_genuine_linear_signal_recovered_oos():
    rng = np.random.default_rng(1)
    rows = []
    for d in range(20):
        for _ in range(50):
            x = rng.standard_normal()
            y = 0.8 * x + rng.standard_normal() * 0.2
            rows.append({"product_id": "P", "delivery_date": d, "x": x, "y": y})
    df = pd.DataFrame(rows)
    wf = product_walk_forward(df, ["x"], "y", min_train_dates=8, min_train_rows=50)
    scores = score_walk_forward(wf, "y")
    pooled = scores[scores["product_id"] == "ALL_POOLED"].iloc[0]
    assert pooled["oos_correlation"] > 0.6


def test_products_with_too_few_dates_are_skipped():
    df = pd.DataFrame({
        "product_id": ["P"] * 30,
        "delivery_date": list(range(5)) * 6,
        "x": np.random.default_rng(2).standard_normal(30),
        "y": np.random.default_rng(3).standard_normal(30),
    })
    wf = product_walk_forward(df, ["x"], "y", min_train_dates=10)
    assert wf.empty


def test_product_isolation_different_relationships_recovered_separately():
    rng = np.random.default_rng(4)
    rows = []
    for d in range(15):
        for _ in range(40):
            xa = rng.standard_normal()
            ya = 0.7 * xa + rng.standard_normal() * 0.1
            rows.append({"product_id": "A", "delivery_date": d, "x": xa, "y": ya})
            xb = rng.standard_normal()
            yb = -0.7 * xb + rng.standard_normal() * 0.1
            rows.append({"product_id": "B", "delivery_date": d, "x": xb, "y": yb})
    df = pd.DataFrame(rows)
    wf = product_walk_forward(df, ["x"], "y", min_train_dates=8, min_train_rows=40)
    scores = score_walk_forward(wf, "y")
    a_ic = scores.loc[scores["product_id"] == "A", "oos_correlation"].iloc[0]
    b_ic = scores.loc[scores["product_id"] == "B", "oos_correlation"].iloc[0]
    # each product's own model learns ITS OWN (opposite-signed) coefficient,
    # so both predictions track their actual outcome well -- strong POSITIVE
    # correlation for both is what "not blended together" looks like; a
    # single pooled fit across A and B would instead cancel toward zero.
    assert a_ic > 0.9
    assert b_ic > 0.9


def test_score_walk_forward_pooled_row_sums_n():
    wf = pd.DataFrame({
        "product_id": ["A"] * 25 + ["B"] * 25,
        "y": list(np.random.default_rng(5).standard_normal(50)),
        "pred": list(np.random.default_rng(6).standard_normal(50)),
    })
    scores = score_walk_forward(wf, "y")
    pooled = scores[scores["product_id"] == "ALL_POOLED"].iloc[0]
    assert pooled["n"] == 50


def test_score_walk_forward_min_n_filters_sparse_products():
    wf = pd.DataFrame({
        "product_id": ["A"] * 25 + ["B"] * 5,
        "y": list(np.random.default_rng(5).standard_normal(30)),
        "pred": list(np.random.default_rng(6).standard_normal(30)),
    })
    scores = score_walk_forward(wf, "y", min_n=20)
    assert "B" not in set(scores["product_id"])
