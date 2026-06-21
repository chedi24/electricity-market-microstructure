#!/usr/bin/env python
"""11 — Event-level market impact on the front contract.

Reads the reconstructed MBO event parquet (from step 05), replays it once per
symbol-day capturing the mid around every trade at true event resolution, and
fits the marginal-impact exponent for two 'after' definitions: instantaneous
(same packet) and settled (1s later). Avoids the 1-second-sampling smear of
script 10.

Inputs:  data/processed/ng_mbo_events/*.mbo.parquet
Outputs: data/processed/ng_trade_impacts.parquet
         reports/tables/event_impact_summary.csv
         reports/figures/event_impact_vs_size.png

Run:  python scripts/11_event_impact.py
"""
from __future__ import annotations
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from market_microstructure.config import load_config
from market_microstructure.orderbook.trade_impact import extract_trade_impacts
from market_microstructure.analysis.market_impact import impact_vs_size

SETTLE_SECONDS = 1.0
TOP_K_SYMBOLS = 1   # process only the most active contract(s); impact lives there


def _pick_front(files):
    counts = {}
    for f in files:
        s = pd.read_parquet(f, columns=["symbol"])["symbol"].value_counts()
        for k, v in s.items():
            counts[k] = counts.get(k, 0) + int(v)
    return [k for k, _ in sorted(counts.items(), key=lambda kv: -kv[1])[:TOP_K_SYMBOLS]]


def main() -> int:
    cfg = load_config()
    ev_dir = cfg.processed_dir / "ng_mbo_events"
    files = sorted(ev_dir.glob("*.mbo.parquet")) if ev_dir.exists() else []
    if not files:
        print(f"No MBO parquet under {ev_dir}. Run 05 first.", file=sys.stderr)
        return 1

    fronts = _pick_front(files)
    print(f"Front contract(s): {fronts}")

    parts = []
    for f in files:
        ev = pd.read_parquet(f)
        if "degraded" in ev.columns:
            ev = ev[~ev["degraded"]]
        ev = ev[ev["symbol"].isin(fronts)]
        if ev.empty:
            continue
        for sym, g in ev.groupby("symbol"):
            imp = extract_trade_impacts(g, settle_seconds=SETTLE_SECONDS)
            if not imp.empty:
                imp["symbol"] = sym
                parts.append(imp)

    if not parts:
        print("No trade impacts extracted.", file=sys.stderr)
        return 1
    impacts = pd.concat(parts, ignore_index=True)
    impacts.to_parquet(cfg.processed_dir / "ng_trade_impacts.parquet", index=False)
    sym = impacts["symbol"].value_counts().idxmax()
    d = impacts[impacts["symbol"] == sym]
    print(f"{sym}: {len(d):,} trades with event-level mids.")

    rows = [{"metric": "front_contract", "value": sym},
            {"metric": "n_trades", "value": len(d)}]
    fig, ax = plt.subplots(figsize=(8, 5))
    for col, label, color in [("impact_instant", "instantaneous", "tab:blue"),
                              ("impact_settled", "settled (1s)", "tab:orange")]:
        tbl, fit = impact_vs_size(d.rename(columns={col: "impact"})[["size", "impact"]].assign(impact=d[col]))
        pos = tbl[(tbl["size_mean"] > 0) & (tbl["impact_mean"] > 0)] if not tbl.empty else tbl
        if not pos.empty:
            ax.loglog(pos["size_mean"], pos["impact_mean"], "o", color=color, label=f"{label}")
            if fit:
                xs = np.linspace(pos["size_mean"].min(), pos["size_mean"].max(), 50)
                ax.loglog(xs, np.exp(fit["intercept"]) * xs ** fit["lambda"], "-", color=color,
                          label=f"{label} fit λ={fit['lambda']:.2f}")
                rows.append({"metric": f"lambda_{col}", "value": round(fit["lambda"], 3)})
                print(f"  {label}: λ = {fit['lambda']:.3f}  ({pos.shape[0]} bins)")
    # reference sqrt slope
    ax.set_xlabel("trade size"); ax.set_ylabel("mean signed impact (price units)")
    ax.set_title(f"Event-level marginal impact vs size — {sym}")
    ax.legend(fontsize=8)
    cfg.figures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(cfg.figures_dir / "event_impact_vs_size.png", dpi=120, bbox_inches="tight")
    plt.close(fig); print("  ok   event_impact_vs_size.png")

    cfg.tables_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(cfg.tables_dir / "event_impact_summary.csv", index=False)
    print(f"  median |impact_instant| = {d['impact_instant'].abs().median():.6f} "
          f"(tick = {cfg.tick_size})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
