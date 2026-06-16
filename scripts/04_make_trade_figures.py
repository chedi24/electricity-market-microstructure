#!/usr/bin/env python
"""04 — Trade-layer figures -> reports/figures/*.png.

Each figure is attempted independently; a skipped figure logs why and does not
abort the others.

Run:  python scripts/04_make_trade_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from market_microstructure.analysis.roll_analysis import detect_roll
from market_microstructure.config import load_config
from market_microstructure.features import trade_metrics as tm
from market_microstructure.visualization import plots


def _report(result) -> None:
    if isinstance(result, Path):
        print(f"  ok   {result.name}")
    else:
        print(f"  skip {result}")


def main() -> int:
    cfg = load_config()
    trades_path = cfg.processed_dir / "ng_trades.parquet"
    if not trades_path.exists():
        print(f"Missing {trades_path}. Run 01 first.", file=sys.stderr)
        return 1
    trades = pd.read_parquet(trades_path)
    clean = trades[~trades["degraded"]] if "degraded" in trades.columns else trades

    summary = tm.daily_symbol_summary(clean)
    flow = tm.aggressor_flow_summary(clean)
    curve = tm.intraday_volume_curve(clean, tz=cfg.tz_exchange)

    # Determine the empirical front symbol (most total volume).
    front = None
    if not summary.empty:
        front = summary.groupby("symbol")["volume"].sum().idxmax()

    # Bars are optional (only used for the price/volume panel).
    freq_tag = cfg.bar_freq.replace(" ", "")
    bars_path = cfg.processed_dir / f"ng_bars_{freq_tag}.parquet"
    bars = pd.read_parquet(bars_path) if bars_path.exists() else pd.DataFrame()

    roll = detect_roll(summary)
    roll_syms = [roll["from_symbol"], roll["to_symbol"]] if roll else None

    print("Figures:")
    _report(plots.daily_volume_by_symbol(summary, cfg.figures_dir))
    _report(plots.top_symbols_by_volume(summary, cfg.figures_dir))
    _report(plots.intraday_volume_curve(curve, cfg.figures_dir, tz_label=cfg.tz_exchange))
    _report(plots.front_contract_price_volume(bars, front, cfg.figures_dir))
    _report(plots.aggressor_imbalance(flow, front, cfg.figures_dir))
    _report(plots.roll_migration(summary, cfg.figures_dir, symbols=roll_syms))

    if roll:
        print(f"Detected roll: {roll['from_symbol']} -> {roll['to_symbol']} on {roll['roll_date']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
