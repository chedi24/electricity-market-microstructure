#!/usr/bin/env python
"""25 — Conservative executable-price backtest with a final recommendation
(item 10).

Simulates trading a directional position signal against ONE reconstructed
book, charging book-walking cost, a flat exchange fee, and execution
latency, and skipping trades the visible depth cannot support (capacity).
Reports Sharpe, max drawdown, turnover, fill rate, and a plain-text
recommendation.

Inputs:
  book_samples  : reconstructed book samples for ONE contract, from
                  `reconstruct_and_sample` (ts, mid, bid_px_i/bid_sz_i,
                  ask_px_i/ask_sz_i).
  position_csv  : ts, position (the target position series to execute --
                  e.g. derived from script 24's walk-forward predictions).

Run:  python scripts/25_executable_backtest.py <book_samples.parquet> <position.csv> \
        [--trade-size 5.0] [--latency-s 1.0] [--fee 0.045] [--levels 5] [--min-fill-frac 0.8]
"""
from __future__ import annotations

import argparse

import pandas as pd

from market_microstructure.analysis.executable_backtest import (
    executable_report, simulate_execution,
)
from market_microstructure.config import load_config


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("book_samples")
    ap.add_argument("position_csv")
    ap.add_argument("--trade-size", type=float, default=5.0)
    ap.add_argument("--latency-s", type=float, default=1.0)
    ap.add_argument("--fee", type=float, default=0.045)
    ap.add_argument("--levels", type=int, default=5)
    ap.add_argument("--min-fill-frac", type=float, default=0.8)
    ap.add_argument("--periods-per-year", type=float, default=525_600.0,
                    help="annualization factor matching the book's sample frequency "
                         "(default: per-minute, 60s grid)")
    args = ap.parse_args()

    samples = (pd.read_parquet(args.book_samples) if args.book_samples.endswith(".parquet")
              else pd.read_csv(args.book_samples))
    pos_df = pd.read_csv(args.position_csv, parse_dates=["ts"])
    position = pos_df.set_index(pos_df.index)["position"]

    sim = simulate_execution(samples, position, trade_size=args.trade_size,
                             latency_s=args.latency_s, fee_per_mwh=args.fee,
                             levels=args.levels, min_fill_frac=args.min_fill_frac)
    report = executable_report(sim, periods_per_year=args.periods_per_year)

    cfg = load_config()
    cfg.tables_dir.mkdir(parents=True, exist_ok=True)
    sim.to_parquet(cfg.processed_dir / "executable_backtest_sim.parquet", index=False)
    pd.DataFrame([report]).to_csv(cfg.tables_dir / "executable_backtest_report.csv", index=False)

    print("Executable backtest report:")
    for k, v in report.items():
        print(f"  {k:32s} {v}")
    print(f"\nWrote {cfg.tables_dir / 'executable_backtest_report.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
