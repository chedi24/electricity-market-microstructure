#!/usr/bin/env python
"""07 — Order-book metrics -> reports/tables/orderbook_summary.csv (+ OFI column).

Run:  python scripts/07_compute_orderbook_metrics.py
"""
from __future__ import annotations
import sys
import pandas as pd
from market_microstructure.config import load_config
from market_microstructure.orderbook import book_metrics as bm


def main() -> int:
    cfg = load_config()
    src = cfg.processed_dir / "ng_orderbook_top.parquet"
    if not src.exists():
        print(f"Missing {src}. Run 06 first.", file=sys.stderr)
        return 1
    samples = pd.read_parquet(src)

    rows, enriched = [], []
    for sym, g in samples.groupby("symbol"):
        g = bm.add_microprice_imbalance(g.sort_values("ts")).reset_index(drop=True)
        g["ofi"] = bm.order_flow_imbalance(g)
        enriched.append(g.assign(symbol=sym))
        rows.append(bm.summarize(g, symbol=sym))

    cfg.tables_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(cfg.tables_dir / "orderbook_summary.csv", index=False)
    pd.concat(enriched, ignore_index=True).to_parquet(
        cfg.processed_dir / "ng_orderbook_metrics.parquet", index=False)
    print(f"Wrote orderbook_summary.csv ({len(summary)} symbols) and ng_orderbook_metrics.parquet.")
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
