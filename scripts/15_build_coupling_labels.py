#!/usr/bin/env python
"""15 — Build FR-DE coupling/decoupling ground-truth labels from ENTSO-E.

Fetches physical cross-border flows and day-ahead NTC for FR <-> DE_LU, computes
hourly coupled/decoupled labels (capacity-based definition: decoupled when the
interconnector is saturated in either direction), and writes the label series.

Setup (one-time):
  1. Register at https://transparency.entsoe.eu
  2. Email transparency@entsoe.eu, subject "RESTful API access", body = your
     registered email. Token within ~3 working days.
  3. pip install entsoe-py
  4. export ENTSOE_API_KEY=<your token>

Run:  python scripts/15_build_coupling_labels.py [START] [END]
      (dates as YYYY-MM-DD; default: last 365 days)

Output: data/processed/fr_de_coupling_labels.parquet
        reports/tables/coupling_labels_summary.csv
"""
from __future__ import annotations
import os
import sys
import pandas as pd

from market_microstructure.config import load_config
from market_microstructure.data.entsoe_labels import (
    compute_labels, label_summary, fetch_entsoe_inputs)

THRESHOLD = 0.95


def main() -> int:
    api_key = os.environ.get("ENTSOE_API_KEY")
    if not api_key:
        print("Set ENTSOE_API_KEY first (see script docstring for how to get one).",
              file=sys.stderr)
        return 1

    end = pd.Timestamp(sys.argv[2], tz="Europe/Paris") if len(sys.argv) > 2 \
        else pd.Timestamp.now(tz="Europe/Paris").normalize()
    start = pd.Timestamp(sys.argv[1], tz="Europe/Paris") if len(sys.argv) > 1 \
        else end - pd.Timedelta(days=365)
    print(f"Fetching FR<->DE_LU flows and NTC: {start.date()} -> {end.date()}")

    flow_fd, flow_df, ntc_fd, ntc_df = fetch_entsoe_inputs(api_key, start, end)
    print(f"  flows: {len(flow_fd):,} / {len(flow_df):,} hours; "
          f"NTC: {len(ntc_fd):,} / {len(ntc_df):,}")

    labels = compute_labels(flow_fd, flow_df, ntc_fd, ntc_df, threshold=THRESHOLD)
    cfg = load_config()
    cfg.processed_dir.mkdir(parents=True, exist_ok=True)
    labels.to_parquet(cfg.processed_dir / "fr_de_coupling_labels.parquet")

    s = label_summary(labels)
    cfg.tables_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([s]).to_csv(cfg.tables_dir / "coupling_labels_summary.csv", index=False)
    print("Summary:", s)
    print("Labels written to data/processed/fr_de_coupling_labels.parquet")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
