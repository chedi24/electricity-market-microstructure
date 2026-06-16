#!/usr/bin/env python
"""05 — Ingest MBO (Dataset B): stream .mbo.csv.zst -> partitioned Parquet.

Memory-bounded chunked read. Drops spreads (config filter) and flags degraded.

Run:  python scripts/05_ingest_databento_ng_mbo.py
"""
from __future__ import annotations
import sys
from market_microstructure.config import load_config
from market_microstructure.data.databento_ng_mbo import convert_mbo_to_parquet


def main() -> int:
    cfg = load_config(); cfg.ensure_dirs()
    out_dir = cfg.processed_dir / "ng_mbo_events"
    files = convert_mbo_to_parquet(
        raw_dir=cfg.raw_dir, out_dir=out_dir, degraded_dates=cfg.degraded_dates,
        job_folder=cfg.mbo_folder,
        outrights_only=cfg.raw.get("filters", {}).get("outrights_only", True),
    )
    if not files:
        print(f"No .mbo.csv.zst files found under {cfg.raw_dir}.", file=sys.stderr)
        return 1
    print(f"Converted {len(files)} MBO file(s) -> {out_dir}/ (one parquet per day).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
