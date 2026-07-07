#!/usr/bin/env python
"""17 — Walk-forward backtest of the decoupling-forecast strategy on the
synthetic two-zone world. Machinery validation, NOT a market result.

Simulates two zones with a known coupling process, runs the two-headed
forecaster (P(decouple) x P(long A outperforms B)) walk-forward with rolling
refits, applies half-spread + per-MWh fee costs, and prints the QR-style
performance report against the always-on pair-carry benchmark.

When XBID data lands, this same harness runs unchanged with real zone frames
and real coupling labels; only the data source is swapped.

Run:  python scripts/17_backtest_synthetic.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from market_microstructure.analysis.backtest_harness import (
    BacktestConfig, benchmark_pair_hold, report, walk_forward,
)
from market_microstructure.analysis.two_zone_sim import simulate
from market_microstructure.config import load_config

N_STEPS = 30_000     # 60s-step synthetic days ~= 20 days of continuous data
SEED = 11


def _fmt(k, v):
    if isinstance(v, float):
        return f"  {k:32s} {v:>12,.4f}"
    return f"  {k:32s} {v:>12}"


def main() -> int:
    cfg_paths = load_config()
    print(f"Simulating two-zone world: n={N_STEPS:,}, seed={SEED}")
    zone_a, zone_b, state = simulate(n=N_STEPS, seed=SEED)
    print(f"  ground truth: {state.mean():.1%} of steps DECOUPLED")

    periods_per_year = 365.25 * 24 * 60   # 60s grid, 24/7 market

    # Untuned config: default knobs (flip at p=0.5, no min-hold).
    cfg_untuned = BacktestConfig(
        freq="60s", feature_window=60,
        train_periods=6000, refit_every=1000,
        p_decouple_threshold=0.5, hedge_fee_per_mwh=0.045,
    )
    # Tuned config: 0.10 confidence band around 0.5 and 20-period min hold.
    # Mean regime length in the simulator is 1/(1-p_stay) ~= 50 steps, so a
    # 20-step lock stays well within a typical decoupled episode.
    cfg_tuned = BacktestConfig(
        freq="60s", feature_window=60,
        train_periods=6000, refit_every=1000,
        p_decouple_threshold=0.5, hedge_fee_per_mwh=0.045,
        direction_confidence=0.10, min_hold_periods=20,
    )

    bt_u = walk_forward(zone_a, zone_b, state, cfg_untuned)
    bt_t = walk_forward(zone_a, zone_b, state, cfg_tuned)

    rep_u = report(bt_u, periods_per_year=periods_per_year, column="net_pnl")
    rep_t = report(bt_t, periods_per_year=periods_per_year, column="net_pnl")

    # pair-carry benchmark on the tuned frame (both frames share ret_a_fwd/ret_b_fwd)
    bench_net = benchmark_pair_hold(bt_t)
    bench_bt = bt_t.assign(pos_a=1.0, pos_b=-1.0,
                           gross_pnl=bt_t["ret_a_fwd"] - bt_t["ret_b_fwd"],
                           net_pnl=bench_net,
                           cost=(bt_t["ret_a_fwd"] - bt_t["ret_b_fwd"]) - bench_net)
    rep_b = report(bench_bt, periods_per_year=periods_per_year, column="net_pnl")

    def _dump(name, rep):
        print(f"\n=== {name} ===")
        for k, v in rep.items():
            print(_fmt(k, v))

    _dump("UNTUNED strategy (flip at p=0.5, no min-hold)", rep_u)
    _dump("TUNED strategy (dir band 0.10, min hold 20)", rep_t)
    _dump("BENCHMARK: always long A / short B", rep_b)

    # equity curves
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(bt_u.index, bt_u["net_pnl"].cumsum(),
            label=f"untuned net (Sharpe {rep_u['sharpe']:.2f})", lw=0.9, alpha=0.7)
    ax.plot(bt_t.index, bt_t["net_pnl"].cumsum(),
            label=f"tuned net (Sharpe {rep_t['sharpe']:.2f})", lw=1.2)
    ax.plot(bt_t.index, bench_net.cumsum(),
            label=f"pair-carry benchmark (Sharpe {rep_b['sharpe']:.2f})",
            lw=0.9, alpha=0.7)
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_title("Synthetic backtest: cumulative EUR/MWh per MW held "
                 "(untuned vs tuned vs benchmark)")
    ax.set_ylabel("cumulative PnL")
    ax.legend()
    fig_dir = cfg_paths.figures_dir
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_path = fig_dir / "backtest_synthetic_equity.png"
    fig.savefig(fig_path, dpi=120, bbox_inches="tight"); plt.close(fig)
    print(f"\nEquity curves: {fig_path}")

    tables_dir = cfg_paths.tables_dir
    tables_dir.mkdir(parents=True, exist_ok=True)
    tbl = pd.DataFrame({"untuned_net": rep_u, "tuned_net": rep_t,
                        "benchmark_net": rep_b})
    tbl.to_csv(tables_dir / "backtest_synthetic_report.csv")
    print(f"Report table:  {tables_dir / 'backtest_synthetic_report.csv'}")

    print("\nReading the result:")
    print("  Untuned vs tuned isolates the position-rule effect: same signal,")
    print("  same cost model, only the direction-confidence band and min-hold")
    print("  differ. Improvement (or lack thereof) tells us how much of the")
    print("  untuned loss was whipsaw. On real XBID, tune both against a small")
    print("  in-sample slice; NEVER against the held-out tail.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
