#!/usr/bin/env python
"""20 — Classify contracts into good/usable/rejected quality tiers and
diagnose the cause of crossed/one-sided snapshots (item 2).

Inputs:
  events_path    : one file (parquet or csv) with ALL contracts' MBO events;
                   columns ts_event, action, side, price, size, order_id,
                   contract_id, and optionally sequence, flags.
  validation_csv : the existing per-contract validation table (contract_id,
                   n_rows, crossed_fraction, n_one_sided or one_sided_fraction,
                   n_large_gaps), e.g. epex_orderbook_validation.csv.

Cause diagnosis replays raw events per contract, so it is run on the worst
crossed-fraction tail first and capped by --max-contracts-for-diagnosis
rather than all 1,191 by default.

Outputs: reports/tables/quality_tiers.csv, crossed_cause_summary.csv,
crossed_cause_detail.csv.

Run:  python scripts/20_quality_tiers.py <events_path> <validation_csv>
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from market_microstructure.config import load_config
from market_microstructure.orderbook.quality import (
    cause_summary, diagnose_crossed_causes, quality_report, tier_counts,
)


def _read(path: str) -> pd.DataFrame:
    return pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("events_path")
    ap.add_argument("validation_csv")
    ap.add_argument("--max-contracts-for-diagnosis", type=int, default=200,
                    help="cap on contracts replayed for cause diagnosis "
                         "(worst crossed-fraction tail first)")
    args = ap.parse_args()

    cfg = load_config()
    validation = pd.read_csv(args.validation_csv)
    tiers = quality_report(validation)
    counts = tier_counts(tiers)
    print("Quality tier counts:")
    print(counts.to_string())

    cfg.tables_dir.mkdir(parents=True, exist_ok=True)
    tiers.to_csv(cfg.tables_dir / "quality_tiers.csv", index=False)
    print(f"\nWrote {cfg.tables_dir / 'quality_tiers.csv'}")

    events = _read(args.events_path)
    worst = tiers.sort_values("crossed_fraction", ascending=False)["contract_id"]
    targets = worst.head(args.max_contracts_for_diagnosis)

    all_diag = []
    for i, cid in enumerate(targets, 1):
        g = events[events["contract_id"] == cid]
        if g.empty:
            continue
        diag = diagnose_crossed_causes(g)
        if not diag.empty:
            diag.insert(0, "contract_id", cid)
            all_diag.append(diag)
        if i % 25 == 0:
            print(f"  diagnosed {i}/{len(targets)} contracts...")

    if not all_diag:
        print("No crossed/one-sided snapshots found in the diagnosed contracts.", file=sys.stderr)
        return 0

    diag_all = pd.concat(all_diag, ignore_index=True)
    summary = cause_summary(diag_all)
    diag_all.to_csv(cfg.tables_dir / "crossed_cause_detail.csv", index=False)
    summary.to_csv(cfg.tables_dir / "crossed_cause_summary.csv", index=False)
    print(f"\nCause summary (pooled across {len(targets)} contracts):")
    print(summary.to_string(index=False))
    print(f"\nWrote {cfg.tables_dir / 'crossed_cause_summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
