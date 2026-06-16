#!/usr/bin/env python
"""03 — Trade-based microstructure metrics -> reports/tables/*.csv.

Writes daily_symbol_summary.csv and aggressor_flow_summary.csv.

Run:  python scripts/03_compute_trade_metrics.py
"""

from __future__ import annotations

import sys

import pandas as pd

from market_microstructure.config import load_config
from market_microstructure.features.trade_metrics import (
    aggressor_flow_summary,
    daily_symbol_summary,
    most_liquid_symbol_by_date,
)


def main() -> int:
    cfg = load_config()
    src = cfg.processed_dir / "ng_trades.parquet"
    if not src.exists():
        print(f"Missing {src}. Run 01 first.", file=sys.stderr)
        return 1

    trades = pd.read_parquet(src)
    clean = trades[~trades["degraded"]] if "degraded" in trades.columns else trades

    summary = daily_symbol_summary(clean)
    flow = aggressor_flow_summary(clean)
    liquid = most_liquid_symbol_by_date(summary)

    cfg.tables_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(cfg.tables_dir / "daily_symbol_summary.csv", index=False)
    flow.to_csv(cfg.tables_dir / "aggressor_flow_summary.csv", index=False)

    print(f"Wrote daily_symbol_summary.csv ({len(summary)} rows) and "
          f"aggressor_flow_summary.csv ({len(flow)} rows).")
    if not liquid.empty:
        print("Most liquid symbol per date:")
        print(liquid.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
