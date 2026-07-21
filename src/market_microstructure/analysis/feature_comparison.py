"""Baseline vs. replacement-derived features: genuine incremental OOS value?

Item 9: reuses `product_walk_forward` twice -- once with the baseline book
features alone, once with baseline + replacement-derived features together
-- and reports the DELTA in OOS correlation, directional accuracy and MSE.
An improvement in the combined fit is the honest answer to "do
replacements add value"; an unchanged or worse fit means they do not,
regardless of how promising the raw abnormal-impact numbers (item 6)
looked in isolation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .product_walk_forward import product_walk_forward, score_walk_forward


def build_replacement_features(replacements: pd.DataFrame, freq: str = "60s",
                               contract_col: str = "contract_id") -> pd.DataFrame:
    """Aggregate classified replacement events (see `classify_replacements`)
    into per-contract, per-time-bucket features, at the same granularity as
    the baseline book features so the two sets can be joined and compared
    head to head.

    One example feature set (swap in whichever is most useful):
      repl_net_class_imbalance : (n(quote_improvement) - n(quote_withdrawal))
                                 / total replacements in the bucket
      repl_best_quote_share    : fraction of replacements at the best quote
      repl_size_delta          : sum(new_size - old_size) in the bucket
      repl_n_events            : replacement count in the bucket
    """
    df = replacements.copy()
    df["bucket"] = pd.to_datetime(df["ts"], utc=True).dt.floor(freq)

    def _agg(g: pd.DataFrame) -> pd.Series:
        n = len(g)
        n_imp = int((g["replacement_class"] == "quote_improvement").sum())
        n_wd = int((g["replacement_class"] == "quote_withdrawal").sum())
        n_best = int((g["book_location"] == "best_quote").sum())
        return pd.Series({
            "repl_net_class_imbalance": (n_imp - n_wd) / n if n else np.nan,
            "repl_best_quote_share": n_best / n if n else np.nan,
            "repl_size_delta": float((g["new_size"] - g["old_size"]).sum()),
            "repl_n_events": n,
        })

    return (df.groupby([contract_col, "bucket"]).apply(_agg)
           .reset_index())


def compare_feature_sets(df: pd.DataFrame, target_col: str,
                         baseline_cols: list[str], incremental_cols: list[str],
                         product_col: str = "product_id", date_col: str = "delivery_date",
                         min_train_dates: int = 10, min_train_rows: int = 50,
                         ) -> pd.DataFrame:
    """Per-product (plus pooled) OOS metrics for baseline features alone vs.
    baseline + incremental features together, with the delta.

    `delta_correlation > 0` and `delta_mse < 0` together are the signature
    of a genuine incremental improvement.
    """
    base_wf = product_walk_forward(df, baseline_cols, target_col, product_col,
                                   date_col, min_train_dates, min_train_rows)
    full_wf = product_walk_forward(df, baseline_cols + incremental_cols, target_col,
                                   product_col, date_col, min_train_dates, min_train_rows)

    base_score = score_walk_forward(base_wf, target_col, product_col).rename(columns={
        "n": "baseline_n", "oos_correlation": "baseline_oos_correlation",
        "oos_directional_accuracy": "baseline_oos_directional_accuracy",
        "oos_mse": "baseline_oos_mse"})
    full_score = score_walk_forward(full_wf, target_col, product_col).rename(columns={
        "n": "full_n", "oos_correlation": "full_oos_correlation",
        "oos_directional_accuracy": "full_oos_directional_accuracy",
        "oos_mse": "full_oos_mse"})

    merged = base_score.merge(full_score, on=product_col, how="outer")
    merged["delta_correlation"] = merged["full_oos_correlation"] - merged["baseline_oos_correlation"]
    merged["delta_directional_accuracy"] = (merged["full_oos_directional_accuracy"]
                                            - merged["baseline_oos_directional_accuracy"])
    merged["delta_mse"] = merged["full_oos_mse"] - merged["baseline_oos_mse"]
    return merged
