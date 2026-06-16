#!/usr/bin/env python
"""01 — Ingest Databento NG trades (Dataset A) -> data/processed/ng_trades.parquet.

Loads every *.trades.dbn.zst from the trades job folder in data/raw/, standardizes
the schema, flags degraded dates, and writes one Parquet file.

Run:  python scripts/01_ingest_databento_ng_trades.py
"""

from __future__ import annotations

import sys

from market_microstructure.config import load_config
from market_microstructure.data.databento_ng_trades import load_all_trades


def main() -> int:
    cfg = load_config()
    cfg.ensure_dirs()

    trades = load_all_trades(
        raw_dir=cfg.raw_dir,
        degraded_dates=cfg.degraded_dates,
        job_folder=cfg.trades_folder,
        drop_degraded=False,  # keep, but flagged — analysis layer can exclude
        outrights_only=cfg.raw.get("filters", {}).get("outrights_only", True),
    )
    if trades.empty:
        print(
            "No trades files found. Place the GLBX-* trades job folder under "
            f"{cfg.raw_dir} (files matching *.trades.dbn.zst).",
            file=sys.stderr,
        )
        return 1

    out = cfg.processed_dir / "ng_trades.parquet"
    trades.to_parquet(out, index=False)
    n_deg = int(trades["degraded"].sum())
    print(
        f"Wrote {out} — {len(trades):,} trades, "
        f"{trades['symbol'].nunique()} symbols, "
        f"{trades['date'].nunique()} dates ({n_deg:,} rows on degraded dates, flagged)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
