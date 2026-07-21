#!/usr/bin/env python
"""23 — Test stability of the replacement-impact effect across cuts (item 7).

Slices the abnormal-impact dataset (from script 21) by product/delivery
hour/quarter index (needs a manifest), replacement size, volatility regime,
and distance from the touch, and reports whether the effect's sign and
magnitude hold up across each cut, or is concentrated in one slice.

Run:  python scripts/23_replacement_stability.py <replacement_events.parquet> [manifest.csv]
"""
from __future__ import annotations

import sys

import pandas as pd

from market_microstructure.analysis.replacement_stability import (
    add_cut_columns, stability_across_cut, stability_summary,
)
from market_microstructure.config import load_config
from market_microstructure.orderbook.replacement_events import add_distance_from_touch

ABNORMAL_COLS = [f"abnormal_fwd_mid_change_{h}" for h in (1, 5, 10, 20, 50, 100)]
CUT_COLS = ["delivery_hour", "quarter_index", "size_bucket", "vol_regime", "distance_bucket"]


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python scripts/23_replacement_stability.py "
              "<replacement_events.parquet> [manifest.csv]", file=sys.stderr)
        return 1

    reps = pd.read_parquet(sys.argv[1])
    reps = add_distance_from_touch(reps)
    manifest = pd.read_csv(sys.argv[2], parse_dates=["delivery_start"]) if len(sys.argv) > 2 else None
    reps = add_cut_columns(reps, manifest=manifest)

    cfg = load_config()
    cfg.tables_dir.mkdir(parents=True, exist_ok=True)
    abnormal_cols = [c for c in ABNORMAL_COLS if c in reps.columns]
    if not abnormal_cols:
        print("No abnormal_* columns found; run script 21 first.", file=sys.stderr)
        return 1

    all_tables, all_summaries = [], []
    for cut_col in CUT_COLS:
        if cut_col not in reps.columns:
            print(f"skip {cut_col}: column not present (needs manifest for delivery_hour/quarter_index)")
            continue
        for h in abnormal_cols:
            tab = stability_across_cut(reps, h, cut_col)
            if tab.empty:
                continue
            tab.insert(0, "cut_dimension", cut_col)
            tab.insert(1, "horizon", h)
            all_tables.append(tab)
            summ = stability_summary(tab)
            summ.insert(0, "cut_dimension", cut_col)
            summ.insert(1, "horizon", h)
            all_summaries.append(summ)

    if not all_summaries:
        print("No stability results produced (too few observations per cut?).", file=sys.stderr)
        return 1

    detail = pd.concat(all_tables, ignore_index=True)
    summary = pd.concat(all_summaries, ignore_index=True)
    detail.to_csv(cfg.tables_dir / "replacement_stability_detail.csv", index=False)
    summary.to_csv(cfg.tables_dir / "replacement_stability_summary.csv", index=False)

    print("Stability summary (sign_consistency near 1 and small mean_range = stable):")
    print(summary.to_string(index=False))
    print(f"\nWrote {cfg.tables_dir / 'replacement_stability_summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
