#!/usr/bin/env python
"""15 — Build FR-DE_LU coupling/decoupling ground-truth labels from ENTSO-E.

PRIMARY label is price-based: DECOUPLED when the FR and DE_LU day-ahead prices
diverge, |P_FR - P_DE| > THRESHOLD_EUR (EUR/MWh); otherwise COUPLED. This is the
canonical definition and the only viable one for FR-DE_LU, which is a Core
FLOW-BASED coupled border: ENTSO-E publishes no bilateral day-ahead NTC for it,
so the capacity-based label (scripts/entsoe_labels.compute_labels) cannot be
built here. See the entsoe_labels module docstring.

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
    compute_price_labels, label_summary, fetch_entsoe_prices)

THRESHOLD_EUR = 1.0   # |P_FR - P_DE| above this EUR/MWh => decoupled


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
    print(f"Fetching FR / DE_LU day-ahead prices: {start.date()} -> {end.date()}")

    price_fr, price_de = fetch_entsoe_prices(api_key, start, end)
    print(f"  prices: FR {len(price_fr):,} / DE_LU {len(price_de):,} intervals")

    labels = compute_price_labels(price_fr, price_de, threshold=THRESHOLD_EUR)
    cfg = load_config()
    cfg.processed_dir.mkdir(parents=True, exist_ok=True)
    labels.to_parquet(cfg.processed_dir / "fr_de_coupling_labels.parquet")

    s = label_summary(labels)
    cfg.tables_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([s]).to_csv(cfg.tables_dir / "coupling_labels_summary.csv", index=False)
    print(f"Label: decoupled = |P_FR - P_DE| > {THRESHOLD_EUR} EUR/MWh")
    print("Summary:", s)
    print("Labels written to data/processed/fr_de_coupling_labels.parquet")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
