#!/usr/bin/env python
"""24 — Product-aligned walk-forward (item 8), and baseline-vs-replacement
feature comparison (item 9).

Replaces per-contract independent fits (Section 4.3/5.5 of the paper) with
models trained on earlier delivery dates of the SAME product and evaluated
on later ones. If replacement-derived features are supplied, also reports
whether they add genuine incremental OOS value on top of the baseline book
features.

Input: one per-timestamp feature table with columns product_id,
delivery_date, a target column, baseline feature columns, and optionally
replacement feature columns (see `build_replacement_features`).

Run:  python scripts/24_product_walk_forward.py <features.csv> <target_col> \
        --baseline col1,col2,... [--incremental col3,col4,...]
"""
from __future__ import annotations

import argparse

import pandas as pd

from market_microstructure.analysis.feature_comparison import compare_feature_sets
from market_microstructure.analysis.product_walk_forward import (
    product_walk_forward, score_walk_forward,
)
from market_microstructure.config import load_config


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("features_csv")
    ap.add_argument("target_col")
    ap.add_argument("--baseline", required=True, help="comma-separated baseline feature columns")
    ap.add_argument("--incremental", default=None,
                    help="comma-separated incremental (e.g. replacement-derived) feature columns")
    ap.add_argument("--min-train-dates", type=int, default=10)
    ap.add_argument("--min-train-rows", type=int, default=50)
    args = ap.parse_args()

    df = pd.read_csv(args.features_csv, parse_dates=["delivery_date"])
    baseline_cols = args.baseline.split(",")
    cfg = load_config()
    cfg.tables_dir.mkdir(parents=True, exist_ok=True)

    if args.incremental:
        incremental_cols = args.incremental.split(",")
        cmp = compare_feature_sets(df, args.target_col, baseline_cols, incremental_cols,
                                   min_train_dates=args.min_train_dates,
                                   min_train_rows=args.min_train_rows)
        cmp.to_csv(cfg.tables_dir / "product_walk_forward_comparison.csv", index=False)
        print("Baseline vs baseline+incremental, per product (ALL_POOLED = pooled OOS):")
        print(cmp.to_string(index=False))
        print(f"\nWrote {cfg.tables_dir / 'product_walk_forward_comparison.csv'}")
    else:
        wf = product_walk_forward(df, baseline_cols, args.target_col,
                                  min_train_dates=args.min_train_dates,
                                  min_train_rows=args.min_train_rows)
        scores = score_walk_forward(wf, args.target_col)
        scores.to_csv(cfg.tables_dir / "product_walk_forward_summary.csv", index=False)
        print("Product-aligned walk-forward OOS scores:")
        print(scores.to_string(index=False))
        print(f"\nWrote {cfg.tables_dir / 'product_walk_forward_summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
