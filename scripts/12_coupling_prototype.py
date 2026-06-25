#!/usr/bin/env python
"""12 — Cross-book coupling prototype on two linked contracts.

Demonstrates the France-Germany coupling methodology on a structural analogue:
two adjacent, economically linked natural-gas maturities. Computes the three
coupling signals (rolling return correlation = coupling-state series; lead-lag
cross-correlation; spread co-movement) on data already in hand.

NOT a result about electricity. A methodological proof-of-concept of the
machinery the XBID France-Germany analysis will use.

Inputs:  data/processed/ng_orderbook_metrics.parquet  (symbol, ts, mid, spread)
Outputs: reports/figures/coupling_rolling_correlation.png
         reports/figures/coupling_lead_lag.png
         reports/figures/coupling_spread_comovement.png
         reports/tables/coupling_summary.csv

Run:  python scripts/12_coupling_prototype.py
"""
from __future__ import annotations
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from market_microstructure.config import load_config
from market_microstructure.analysis import coupling as cp

FREQ = "10s"
ROLL_WINDOW = 180   # 180 * 10s = 30 min
MAX_LAG = 30        # +/- 30 * 10s = +/- 5 min
GAP = pd.Timedelta("1h")   # break the plotted line across session gaps


def _break_gaps(series):
    """Insert NaNs where consecutive timestamps jump more than GAP, so the line
    is not drawn across overnight/weekend gaps (avoids fake diagonal trends)."""
    s = series.dropna()
    if s.empty:
        return s
    out = s.copy()
    jumps = s.index.to_series().diff() > GAP
    for t in s.index[jumps.to_numpy()]:
        out.loc[t - pd.Timedelta(milliseconds=1)] = float("nan")
    return out.sort_index()


def main() -> int:
    cfg = load_config()
    path = cfg.processed_dir / "ng_orderbook_metrics.parquet"
    if not path.exists():
        print(f"Missing {path}. Run 07 first.", file=sys.stderr)
        return 1
    df = pd.read_parquet(path)
    have_spread = "spread" in df.columns

    top = df["symbol"].value_counts().head(2).index.tolist()
    if len(top) < 2:
        print("Need at least two contracts.", file=sys.stderr)
        return 1
    a, b = top[0], top[1]
    print(f"Coupling prototype on linked contracts: {a} and {b}")

    da = df[df["symbol"] == a]; db = df[df["symbol"] == b]
    ret = cp.aligned_returns(da[["ts", "mid"]], db[["ts", "mid"]], freq=FREQ)
    print(f"  aligned return samples: {len(ret):,}")

    rc = cp.rolling_return_correlation(ret, window=ROLL_WINDOW)
    tbl, summ = cp.lead_lag(ret, max_lag=MAX_LAG)

    rows = [{"metric": "contract_a", "value": a}, {"metric": "contract_b", "value": b},
            {"metric": "mean_return_correlation", "value": round(float(ret["r_a"].corr(ret["r_b"])), 3)}]
    if summ:
        rows += [{"metric": "lead_lag_peak_steps", "value": summ["peak_lag"]},
                 {"metric": "lead_lag_peak_ccf", "value": round(summ["peak_ccf"], 3)},
                 {"metric": "contemporaneous_ccf", "value": round(summ["contemporaneous_ccf"], 3)},
                 {"metric": "leader", "value": a if summ["leader"] == "a" else (b if summ["leader"] == "b" else "contemporaneous")}]

    cfg.figures_dir.mkdir(parents=True, exist_ok=True)

    # Fig 1: coupling-state series
    if rc.notna().any():
        rc_plot = _break_gaps(rc)
        fig, ax = plt.subplots(figsize=(11, 4))
        ax.plot(rc_plot.index, rc_plot.values, lw=0.8)
        ax.axhline(rc.mean(), color="grey", ls="--", lw=0.8, label=f"mean {rc.mean():.2f}")
        ax.set_ylim(-0.2, 1.0)
        ax.set_title(f"Coupling state: rolling 30-min return correlation — {a} vs {b}")
        ax.set_ylabel("return correlation"); ax.legend()
        fig.savefig(cfg.figures_dir / "coupling_rolling_correlation.png", dpi=120, bbox_inches="tight")
        plt.close(fig); print("  ok   coupling_rolling_correlation.png")

    # Fig 2: lead-lag
    if not tbl.empty:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.bar(tbl["lag"] * 10, tbl["ccf"], width=8)
        ax.axvline(0, color="grey", lw=0.8)
        ax.set_title(f"Lead-lag cross-correlation of returns — {a} vs {b}")
        ax.set_xlabel("lag (seconds);  peak>0 ⇒ first contract leads"); ax.set_ylabel("cross-correlation")
        fig.savefig(cfg.figures_dir / "coupling_lead_lag.png", dpi=120, bbox_inches="tight")
        plt.close(fig); print("  ok   coupling_lead_lag.png")

    # Fig 3: spread co-movement
    if have_spread:
        sc = cp.spread_comovement(da[["ts", "spread"]], db[["ts", "spread"]], freq=FREQ, window=ROLL_WINDOW)
        if sc.notna().any():
            sc_plot = _break_gaps(sc)
            fig, ax = plt.subplots(figsize=(11, 4))
            ax.plot(sc_plot.index, sc_plot.values, lw=0.8, color="tab:orange")
            ax.axhline(sc.mean(), color="grey", ls="--", lw=0.8, label=f"mean {sc.mean():.2f}")
            ax.set_ylim(-0.5, 1.0)
            ax.set_title(f"Shared liquidity: rolling spread co-movement — {a} vs {b}")
            ax.set_ylabel("spread correlation"); ax.legend()
            fig.savefig(cfg.figures_dir / "coupling_spread_comovement.png", dpi=120, bbox_inches="tight")
            plt.close(fig); print("  ok   coupling_spread_comovement.png")
            rows.append({"metric": "mean_spread_comovement", "value": round(float(sc.mean()), 3)})

    cfg.tables_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(cfg.tables_dir / "coupling_summary.csv", index=False)
    if summ:
        lead_txt = "contemporaneous" if summ["leader"] == "contemporaneous" else f"{rows[-1]['value'] if False else (a if summ['leader']=='a' else b)} leads by {abs(summ['peak_lag'])*10}s"
        print(f"  mean return corr = {ret['r_a'].corr(ret['r_b']):.3f}; {lead_txt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
