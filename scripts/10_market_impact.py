#!/usr/bin/env python
"""10 — Market impact on the NG proxy (front contract).

Measures, from the reconstructed mid-price series + trade stream:
  - instantaneous marginal impact vs trade size, with a log-log exponent fit
    (lambda ~ 0.5 => square-root-like concavity);
  - the price-impact response function R(tau).

Inputs:  data/processed/ng_orderbook_metrics.parquet  (ts, mid per symbol)
         data/processed/ng_trades.parquet              (ts_event, side, size, symbol)
Outputs: reports/tables/market_impact_summary.csv
         reports/figures/impact_vs_size.png
         reports/figures/impact_response_function.png

Run:  python scripts/10_market_impact.py
"""
from __future__ import annotations
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from market_microstructure.config import load_config
from market_microstructure.analysis import market_impact as mi


def main() -> int:
    cfg = load_config()
    mid_path = cfg.processed_dir / "ng_orderbook_metrics.parquet"
    tr_path = cfg.processed_dir / "ng_trades.parquet"
    if not mid_path.exists() or not tr_path.exists():
        print("Need ng_orderbook_metrics.parquet (run 07) and ng_trades.parquet (run 01).",
              file=sys.stderr)
        return 1

    mids = pd.read_parquet(mid_path, columns=["symbol", "ts", "mid"])
    front = mids["symbol"].value_counts().idxmax()
    mid = mids[mids["symbol"] == front][["ts", "mid"]]

    trades = pd.read_parquet(tr_path)
    trades = trades[trades["symbol"] == front]
    if "degraded" in trades.columns:
        trades = trades[~trades["degraded"]]
    print(f"Market impact on {front}: {len(trades):,} trades, {len(mid):,} mid samples.")

    per_trade = mi.per_trade_impact(trades, mid, horizon_s=1.0)
    table, fit = mi.impact_vs_size(per_trade)
    resp = mi.response_function(trades, mid)

    rows = [{"metric": "front_contract", "value": front},
            {"metric": "n_trades_used", "value": len(per_trade)}]
    if fit:
        rows += [{"metric": "impact_exponent_lambda", "value": round(fit["lambda"], 3)},
                 {"metric": "impact_fit_bins", "value": fit["n_bins_used"]}]
    if not resp.empty:
        rows.append({"metric": "R_at_1s", "value": float(resp.iloc[0]["R"])})
        rows.append({"metric": "R_at_max_lag", "value": float(resp.iloc[-1]["R"])})
    cfg.tables_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(cfg.tables_dir / "market_impact_summary.csv", index=False)

    # Figure 1: impact vs size, log-log, with fitted slope.
    if not table.empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        pos = table[(table["size_mean"] > 0) & (table["impact_mean"] > 0)]
        ax.loglog(pos["size_mean"], pos["impact_mean"], "o", label="binned impact")
        if fit:
            xs = np.linspace(pos["size_mean"].min(), pos["size_mean"].max(), 50)
            ys = np.exp(fit["intercept"]) * xs ** fit["lambda"]
            ax.loglog(xs, ys, "r-", label=f"fit  λ={fit['lambda']:.2f}")
            # reference square-root line through the first point
            x0, y0 = pos["size_mean"].iloc[0], pos["impact_mean"].iloc[0]
            ax.loglog(xs, y0 * (xs / x0) ** 0.5, "g--", alpha=0.6, label="√ slope (λ=0.5)")
        ax.set_xlabel("trade size"); ax.set_ylabel("mean signed impact")
        ax.set_title(f"Marginal impact vs size — {front} (log-log)")
        ax.legend(); fig.savefig(cfg.figures_dir / "impact_vs_size.png", dpi=120, bbox_inches="tight")
        plt.close(fig); print("  ok   impact_vs_size.png")
    else:
        print("  skip impact_vs_size: no binned data")

    # Figure 2: response function R(tau).
    if not resp.empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(resp["lag_s"], resp["R"], "o-")
        ax.axhline(0, color="grey", lw=0.6); ax.set_xscale("log")
        ax.set_xlabel("lag τ (s, log)"); ax.set_ylabel("R(τ) = E[sign·Δmid]")
        ax.set_title(f"Price-impact response function — {front}")
        fig.savefig(cfg.figures_dir / "impact_response_function.png", dpi=120, bbox_inches="tight")
        plt.close(fig); print("  ok   impact_response_function.png")
    else:
        print("  skip response function: no data")

    if fit:
        print(f"  impact exponent λ = {fit['lambda']:.3f} "
              f"({'concave / sqrt-like' if fit['lambda'] < 0.8 else 'near-linear'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
