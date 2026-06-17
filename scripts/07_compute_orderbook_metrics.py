#!/usr/bin/env python
"""07 — Order-book metrics -> reports/tables/orderbook_summary.csv (+ OFI).

Symbols with < MIN_SAMPLES book samples are far-dated contracts with a stray
quote or two, flagged illiquid=True so the summary reads cleanly. crossed_frac is
the reconstruction-quality check: ~0 on a correct venue book.
"""
from __future__ import annotations
import sys
import pandas as pd
from market_microstructure.config import load_config
from market_microstructure.orderbook import book_metrics as bm

MIN_SAMPLES = 1000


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
        row = bm.summarize(g, symbol=sym)
        row["illiquid"] = row["n_samples"] < MIN_SAMPLES
        rows.append(row)

    cfg.tables_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(rows).sort_values("n_samples", ascending=False)
    summary.to_csv(cfg.tables_dir / "orderbook_summary.csv", index=False)
    pd.concat(enriched, ignore_index=True).to_parquet(
        cfg.processed_dir / "ng_orderbook_metrics.parquet", index=False)

    liquid = summary[~summary["illiquid"]]
    print(f"Wrote orderbook_summary.csv ({len(summary)} symbols, {len(liquid)} liquid >= {MIN_SAMPLES}).")
    print(f"max crossed_frac (liquid symbols): {liquid['crossed_frac'].max():.6f}")
    print(liquid[["symbol", "n_samples", "crossed_frac", "median_spread"]].head(12).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
