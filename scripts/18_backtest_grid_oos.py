#!/usr/bin/env python
"""18 — In-sample grid over position-rule knobs, single OOS readout.

Strict-QR follow-up to script 17. Script 17 hand-picked (direction_confidence,
min_hold_periods) and reported on the whole frame, which is leaky. This script:

  1. Runs the walk-forward FORECAST once (position-rule knobs don't affect it).
  2. Splits the forecast frame at `IN_SAMPLE_FRAC` into in-sample tuning and a
     held-out OOS tail.
  3. Grids (direction_confidence, min_hold_periods), scoring in-sample Sharpe
     with a minimum trade-count floor so a "Sharpe of three trades" cannot win.
  4. Picks the best in-sample viable config and reports OOS metrics for it ONCE.
     Also reports untuned + hand-picked + pair-carry benchmark on the same OOS
     window, for context only. Config selection touches ONLY in-sample data.

Any of these outcomes is honest:
  - Positive OOS Sharpe with survived config -> the harness + signal + tuning
    story is coherent on this synthetic world.
  - Positive in-sample Sharpe that collapses OOS -> the in-sample edge was
    overfit or concentrated in a lucky window.
  - No config clears MIN_TRADES_IN_SAMPLE -> signal is too sparse on this seed.

Run:  python scripts/18_backtest_grid_oos.py
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from market_microstructure.analysis.backtest_harness import (
    BacktestConfig, apply_position_rule, benchmark_pair_hold, report,
    walk_forward_forecast,
)
from market_microstructure.analysis.two_zone_sim import simulate
from market_microstructure.config import load_config

N_STEPS = 30_000
SEED = 11
IN_SAMPLE_FRAC = 0.70
MIN_TRADES_IN_SAMPLE = 15   # floor on in-sample turnovers to trust the Sharpe

DIR_CONF_GRID = [0.0, 0.02, 0.05, 0.10, 0.15]
MIN_HOLD_GRID = [1, 5, 10, 20, 50]


def _sharpe(pnl_series, periods_per_year: float) -> float:
    r = np.asarray(pnl_series, float)
    r = r[np.isfinite(r)]
    if r.size == 0 or r.std() == 0:
        return float("nan")
    return float(r.mean() / r.std() * np.sqrt(periods_per_year))


def _cfg(dc: float = 0.0, mh: int = 1) -> BacktestConfig:
    return BacktestConfig(
        freq="60s", feature_window=60,
        train_periods=6000, refit_every=1000,
        p_decouple_threshold=0.5, hedge_fee_per_mwh=0.045,
        direction_confidence=dc, min_hold_periods=mh,
    )


def _fmt(k, v):
    if isinstance(v, float):
        return f"  {k:32s} {v:>12,.4f}"
    return f"  {k:32s} {v:>12}"


def main() -> int:
    cfg_paths = load_config()
    periods_per_year = 365.25 * 24 * 60   # 60s grid, 24/7 market

    print(f"Simulating two-zone world: n={N_STEPS:,}, seed={SEED}")
    zone_a, zone_b, state = simulate(n=N_STEPS, seed=SEED)
    print(f"  ground truth: {state.mean():.1%} of steps DECOUPLED")

    print("Running walk-forward forecasts (once) ...")
    forecast_frame = walk_forward_forecast(zone_a, zone_b, state, _cfg())

    # Determine the row-count of the applied frame (identical across configs since
    # forecast_frame is fixed and apply_position_rule drops the same NaN tail).
    ref_bt = apply_position_rule(forecast_frame, _cfg())
    n_rows = len(ref_bt)
    split = int(n_rows * IN_SAMPLE_FRAC)
    print(f"Frame: {n_rows:,} rows; in-sample = first {split:,}; "
          f"OOS = last {n_rows - split:,}")

    # ----- grid search on IN-SAMPLE only -----
    print(f"\nGrid: {len(DIR_CONF_GRID)}x{len(MIN_HOLD_GRID)} configs "
          f"(direction_confidence x min_hold_periods)")
    rows = []
    for dc in DIR_CONF_GRID:
        for mh in MIN_HOLD_GRID:
            bt = apply_position_rule(forecast_frame, _cfg(dc, mh))
            in_bt = bt.iloc[:split]
            n_tr = int((in_bt["pos_a"].diff().abs() > 0).sum())
            rows.append({
                "direction_confidence": dc,
                "min_hold_periods": mh,
                "in_sample_sharpe": _sharpe(in_bt["net_pnl"], periods_per_year),
                "in_sample_n_trades": n_tr,
                "in_sample_cum_pnl": float(in_bt["net_pnl"].sum()),
            })
    grid = pd.DataFrame(rows).sort_values("in_sample_sharpe", ascending=False)

    print("\nGrid, top 12 by in-sample Sharpe:")
    print(grid.head(12).to_string(index=False))

    viable = grid[grid["in_sample_n_trades"] >= MIN_TRADES_IN_SAMPLE]
    if viable.empty:
        print(f"\nNo config had >= {MIN_TRADES_IN_SAMPLE} trades in-sample.")
        print("Grid is degenerate on this seed. No defensible OOS number.")
        cfg_paths.tables_dir.mkdir(parents=True, exist_ok=True)
        grid.to_csv(cfg_paths.tables_dir / "backtest_grid_oos.csv", index=False)
        return 0

    best_row = viable.iloc[0]
    dc_star = float(best_row["direction_confidence"])
    mh_star = int(best_row["min_hold_periods"])
    print(f"\nBest in-sample viable config (>= {MIN_TRADES_IN_SAMPLE} trades):")
    print(_fmt("direction_confidence", dc_star))
    print(_fmt("min_hold_periods", mh_star))
    print(_fmt("in_sample_sharpe", float(best_row["in_sample_sharpe"])))
    print(_fmt("in_sample_n_trades", int(best_row["in_sample_n_trades"])))
    print(_fmt("in_sample_cum_pnl", float(best_row["in_sample_cum_pnl"])))

    # ----- single OOS readout -----
    def _oos_report(cfg_):
        bt = apply_position_rule(forecast_frame, cfg_)
        return report(bt.iloc[split:], periods_per_year=periods_per_year,
                      column="net_pnl"), bt.iloc[split:]

    rep_best, oos_best = _oos_report(_cfg(dc_star, mh_star))
    rep_untuned, oos_untuned = _oos_report(_cfg())
    rep_hand, oos_hand = _oos_report(_cfg(0.10, 20))

    # pair-carry benchmark on the OOS window using the untuned frame as scaffold
    bench_net = benchmark_pair_hold(oos_untuned)
    bench_bt = oos_untuned.assign(
        pos_a=1.0, pos_b=-1.0,
        gross_pnl=oos_untuned["ret_a_fwd"] - oos_untuned["ret_b_fwd"],
        net_pnl=bench_net,
        cost=(oos_untuned["ret_a_fwd"] - oos_untuned["ret_b_fwd"]) - bench_net,
    )
    rep_bench = report(bench_bt, periods_per_year=periods_per_year, column="net_pnl")

    def _dump(name, rep):
        print(f"\n=== {name} (OOS, held-out tail) ===")
        for k, v in rep.items():
            print(_fmt(k, v))

    _dump(f"BEST IN-SAMPLE CONFIG (dir={dc_star}, min_hold={mh_star})", rep_best)
    _dump("UNTUNED baseline (dir=0, min_hold=1)", rep_untuned)
    _dump("HAND-PICKED (dir=0.10, min_hold=20) [context only]", rep_hand)
    _dump("BENCHMARK: always long A / short B", rep_bench)

    # persist grid + OOS reports
    cfg_paths.tables_dir.mkdir(parents=True, exist_ok=True)
    grid.to_csv(cfg_paths.tables_dir / "backtest_grid_oos.csv", index=False)
    pd.DataFrame({
        "best_oos": rep_best, "untuned_oos": rep_untuned,
        "handpicked_oos": rep_hand, "benchmark_oos": rep_bench,
    }).to_csv(cfg_paths.tables_dir / "backtest_grid_oos_reports.csv")

    # OOS equity curves
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(oos_best.index, oos_best["net_pnl"].cumsum(),
            label=f"best in-sample OOS (Sharpe {rep_best['sharpe']:.2f})", lw=1.2)
    ax.plot(oos_hand.index, oos_hand["net_pnl"].cumsum(),
            label=f"hand-picked OOS (Sharpe {rep_hand['sharpe']:.2f})",
            lw=0.9, alpha=0.7)
    ax.plot(oos_untuned.index, oos_untuned["net_pnl"].cumsum(),
            label=f"untuned OOS (Sharpe {rep_untuned['sharpe']:.2f})",
            lw=0.9, alpha=0.5)
    ax.plot(oos_untuned.index, bench_net.cumsum(),
            label=f"benchmark OOS (Sharpe {rep_bench['sharpe']:.2f})",
            lw=0.9, alpha=0.5)
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_title("OOS equity: best in-sample config vs untuned vs hand-picked vs benchmark")
    ax.set_ylabel("cumulative PnL (EUR/MWh per MW)")
    ax.legend()
    cfg_paths.figures_dir.mkdir(parents=True, exist_ok=True)
    fig_path = cfg_paths.figures_dir / "backtest_grid_oos_equity.png"
    fig.savefig(fig_path, dpi=120, bbox_inches="tight"); plt.close(fig)
    print(f"\nOOS equity curves: {fig_path}")

    print("\nReading the result:")
    print("  This is the defensible number: config picked on the in-sample slice,")
    print("  OOS reported once on the held-out tail. If OOS Sharpe survives, the")
    print("  tuning is not overfit. If it collapses, the in-sample edge was noise.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
