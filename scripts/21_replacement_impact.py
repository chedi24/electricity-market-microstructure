#!/usr/bin/env python
"""21 — Build the replacement-event dataset, classify events, and estimate
abnormal price impact by class, book location and side (items 4, 5, 6).

Inputs:
  events_path   : one file (parquet or csv) with ALL contracts' MBO events;
                   columns ts_event, action, side, price, size, order_id,
                   contract_id, and optionally sequence.
  manifest_csv  : contract_id -> delivery_start (parseable timestamp).

Outputs: data/processed/replacement_events.parquet (full per-event dataset,
including abnormal impact columns), reports/tables/replacement_impact_summary.csv.

Run:  python scripts/21_replacement_impact.py <events_path> <manifest_csv>
"""
from __future__ import annotations

import sys

import pandas as pd

from market_microstructure.analysis.replacement_impact import (
    abnormal_impact, impact_summary_by_class,
)
from market_microstructure.config import load_config
from market_microstructure.orderbook.replacement_events import (
    classify_replacements, extract_replacement_events,
)

EVENT_HORIZONS = (1, 5, 10, 20, 50, 100)
HORIZON_COLS = [f"fwd_mid_change_{h}" for h in EVENT_HORIZONS]


def _read(path: str) -> pd.DataFrame:
    return pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)


def main() -> int:
    if len(sys.argv) != 3:
        print("Usage: python scripts/21_replacement_impact.py <events_path> <manifest_csv>",
              file=sys.stderr)
        return 1
    events_path, manifest_path = sys.argv[1], sys.argv[2]

    cfg = load_config()
    events = _read(events_path)
    manifest = pd.read_csv(manifest_path, parse_dates=["delivery_start"])
    delivery_map = manifest.set_index("contract_id")["delivery_start"].to_dict()

    contract_ids = events["contract_id"].unique()
    print(f"Processing {len(contract_ids)} contracts...")
    parts = []
    for i, cid in enumerate(contract_ids, 1):
        if cid not in delivery_map:
            continue
        g = events[events["contract_id"] == cid]
        reps = extract_replacement_events(g, delivery_map[cid], event_horizons=EVENT_HORIZONS)
        if reps.empty:
            continue
        reps.insert(0, "contract_id", cid)
        parts.append(reps)
        if i % 50 == 0:
            n_so_far = sum(len(p) for p in parts)
            print(f"  {i}/{len(contract_ids)} contracts, {n_so_far:,} replacements so far")

    if not parts:
        print("No replacement events extracted.", file=sys.stderr)
        return 1

    reps_all = pd.concat(parts, ignore_index=True)
    reps_all = classify_replacements(reps_all)
    reps_all = abnormal_impact(reps_all, HORIZON_COLS)

    cfg.processed_dir.mkdir(parents=True, exist_ok=True)
    reps_all.to_parquet(cfg.processed_dir / "replacement_events.parquet", index=False)

    abnormal_cols = [f"abnormal_{h}" for h in HORIZON_COLS]
    summary = impact_summary_by_class(reps_all, abnormal_cols)
    cfg.tables_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(cfg.tables_dir / "replacement_impact_summary.csv", index=False)

    print(f"\n{len(reps_all):,} replacement events across "
          f"{reps_all['contract_id'].nunique()} contracts")
    print("\nAbnormal impact by class / location / side:")
    print(summary.to_string(index=False))
    print(f"\nWrote {cfg.tables_dir / 'replacement_impact_summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
