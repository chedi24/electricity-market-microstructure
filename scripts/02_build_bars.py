#!/usr/bin/env python
"""02 — Build OHLCV bars -> data/processed/ng_bars_<freq>.parquet.

Reads ng_trades.parquet, excludes degraded dates, builds per-symbol bars.

Run:  python scripts/02_build_bars.py
"""

from __future__ import annotations

import sys

import pandas as pd

from market_microstructure.config import load_config
from market_microstructure.features.bars import build_bars


def main() -> int:
    cfg = load_config()
    src = cfg.processed_dir / "ng_trades.parquet"
    if not src.exists():
        print(f"Missing {src}. Run 01_ingest_databento_ng_trades.py first.", file=sys.stderr)
        return 1

    trades = pd.read_parquet(src)
    clean = trades[~trades["degraded"]] if "degraded" in trades.columns else trades
    bars = build_bars(clean, freq=cfg.bar_freq)

    freq_tag = cfg.bar_freq.replace(" ", "")
    out = cfg.processed_dir / f"ng_bars_{freq_tag}.parquet"
    bars.to_parquet(out, index=False)
    print(f"Wrote {out} — {len(bars):,} bars across {bars['symbol'].nunique()} symbols.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
