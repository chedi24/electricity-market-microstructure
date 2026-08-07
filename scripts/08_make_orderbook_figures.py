#!/usr/bin/env python
"""08 — Order-book figures -> reports/figures/*.png (graceful skips)."""
from __future__ import annotations
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from market_microstructure.config import load_config
from market_microstructure.orderbook import book_metrics as bm


def _format_dates(ax) -> None:
    """Readable, non-overlapping date ticks on a time axis.

    Left to its own devices matplotlib picks a tick count from the axis
    width and lets the labels collide, which is exactly the unreadable-axis
    defect these figures are meant to avoid. AutoDateLocator with a capped
    interval plus right-aligned rotation keeps them legible whatever the
    sample span turns out to be.
    """
    loc = mdates.AutoDateLocator(minticks=4, maxticks=9)
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    for lbl in ax.get_xticklabels():
        lbl.set_rotation(30)
        lbl.set_horizontalalignment("right")


def _save(fig, out_dir: Path, name: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / name
    fig.savefig(p, dpi=120, bbox_inches="tight"); plt.close(fig)
    print(f"  ok   {name}"); return p


def main() -> int:
    cfg = load_config()
    metrics = cfg.processed_dir / "ng_orderbook_metrics.parquet"
    events_dir = cfg.processed_dir / "ng_mbo_events"
    if not metrics.exists():
        print(f"Missing {metrics}. Run 07 first.", file=sys.stderr); return 1
    df = pd.read_parquet(metrics)
    sym = df["symbol"].value_counts().idxmax()
    g = df[df["symbol"] == sym].dropna(subset=["ts"]).sort_values("ts").reset_index(drop=True)
    print(f"Figures (symbol {sym}):")

    sp = g.loc[g["spread"] > 0, ["ts", "spread"]]
    if len(sp):
        fig, ax = plt.subplots(figsize=(11, 4))
        ax.plot(sp["ts"], sp["spread"], lw=0.4, marker=".", ms=1, linestyle="none")
        ax.set_ylim(0, max(sp["spread"].quantile(0.999), 0.001))
        crossed = float((g["spread"] <= 0).mean())
        ax.set_title(f"Spread over time — {sym}  (positive only; {crossed:.4%} crossed excluded)")
        ax.set_ylabel("spread"); _format_dates(ax)
        _save(fig, cfg.figures_dir, "spread_over_time.png")
    else:
        print("  skip spread_over_time: no positive spread values")

    depth_cols = [c for c in g.columns if c.startswith(("bid_sz_", "ask_sz_"))]
    if depth_cols:
        fig, ax = plt.subplots(figsize=(8, 4)); g[depth_cols].mean().plot.bar(ax=ax)
        ax.set_title(f"Mean depth profile — {sym}"); ax.set_ylabel("mean size")
        _save(fig, cfg.figures_dir, "depth_profile.png")
    else:
        print("  skip depth_profile: no depth columns")

    if g["ofi"].notna().any():
        gg = g.copy()
        gap = gg["ts"].diff() > pd.Timedelta("1h")
        gg["cum_ofi"] = gg["ofi"].fillna(0).cumsum()
        gg.loc[gap, "cum_ofi"] = float("nan")
        fig, ax = plt.subplots(figsize=(11, 4)); ax.axhline(0, color="grey", lw=.8)
        ax.plot(gg["ts"], gg["cum_ofi"], lw=0.7)
        ax.set_title(f"Cumulative order-flow imbalance — {sym}")
        ax.set_ylabel("cumulative OFI"); _format_dates(ax)
        _save(fig, cfg.figures_dir, "orderflow_imbalance.png")
    else:
        print("  skip orderflow_imbalance: no OFI")

    files = sorted(events_dir.glob("*.mbo.parquet")) if events_dir.exists() else []
    if files:
        ev = pd.concat((pd.read_parquet(f, columns=["ts_event", "action"]) for f in files),
                       ignore_index=True)
        rates = bm.event_rate_breakdown(ev, freq="5min")
        if not rates.empty:
            fig, ax = plt.subplots(figsize=(11, 4)); rates.plot(ax=ax, lw=0.8)
            ax.set_title("Event-rate breakdown (A/C/M/R/T per 5min)")
            _format_dates(ax)
            _save(fig, cfg.figures_dir, "event_rate_breakdown.png")
        else:
            print("  skip event_rate_breakdown: empty")
    else:
        print("  skip event_rate_breakdown: no MBO parquet")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
