#!/usr/bin/env python
"""06 — Reconstruct the L2 book per symbol-day and sample observables.

Reads the partitioned MBO parquet from step 05, reconstructs from A/C/M/R, and
writes sampled best-bid/ask + depth to data/processed/ng_orderbook_top.parquet.

Run:  python scripts/06_reconstruct_orderbook.py
"""
from __future__ import annotations
import sys
import pandas as pd
from market_microstructure.config import load_config
from market_microstructure.orderbook.reconstruction import reconstruct_and_sample


def main() -> int:
    cfg = load_config()
    ev_dir = cfg.processed_dir / "ng_mbo_events"
    files = sorted(ev_dir.glob("*.mbo.parquet")) if ev_dir.exists() else []
    if not files:
        print(f"No MBO parquet under {ev_dir}. Run 05 first.", file=sys.stderr)
        return 1

    ob = cfg.raw.get("orderbook", {})
    freq = ob.get("sample_freq", "1s")
    levels = int(ob.get("top_levels", 5))

    out_frames = []
    for f in files:
        ev = pd.read_parquet(f)
        ev = ev[~ev["degraded"]] if "degraded" in ev.columns else ev
        for sym, g in ev.groupby("symbol"):
            samples = reconstruct_and_sample(g, sample_freq=freq, levels=levels)
            if samples.empty:
                continue
            samples.insert(0, "symbol", sym)
            out_frames.append(samples)

    if not out_frames:
        print("No book samples produced (no A/C/M/R events?).", file=sys.stderr)
        return 1
    out = pd.concat(out_frames, ignore_index=True)
    dst = cfg.processed_dir / "ng_orderbook_top.parquet"
    out.to_parquet(dst, index=False)
    print(f"Wrote {dst} — {len(out):,} book samples across {out['symbol'].nunique()} symbols.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
