#!/usr/bin/env python
"""09 — Classical stylized-facts checklist on the NG proxy (SF1-SF6)."""
from __future__ import annotations
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from market_microstructure.config import load_config
from market_microstructure.analysis import stylized_facts as sf


def _save(fig, out_dir: Path, name: str):
    out_dir.mkdir(parents=True, exist_ok=True); p = out_dir / name
    fig.savefig(p, dpi=120, bbox_inches="tight"); plt.close(fig); print(f"  ok   {name}"); return p


def main() -> int:
    cfg = load_config(); figs, tables = cfg.figures_dir, cfg.tables_dir
    freq_tag = cfg.bar_freq.replace(" ", "")
    bars_path = cfg.processed_dir / f"ng_bars_{freq_tag}.parquet"
    if not bars_path.exists():
        print(f"Missing {bars_path}. Run 02 first.", file=sys.stderr); return 1
    bars = pd.read_parquet(bars_path)
    front = bars.groupby("symbol")["volume"].sum().idxmax()
    b = bars[bars["symbol"] == front].sort_values("bar_start"); rets = b["log_return"]
    print(f"Stylized facts on front contract {front} ({len(b)} bars):")

    facts = sf.return_facts(rets, max_lag=50)
    summary_rows = [{"metric": "front_contract", "value": front}]
    for k in ("n", "mean", "std", "skew", "excess_kurtosis", "jarque_bera", "hill_alpha"):
        summary_rows.append({"metric": k, "value": facts.get(k)})

    if "acf_returns" in facts:
        lags = np.arange(1, len(facts["acf_returns"]) + 1); ci = 1.96 / np.sqrt(facts["n"])
        fig, ax = plt.subplots(figsize=(10, 4)); ax.bar(lags, facts["acf_returns"], width=0.8)
        ax.axhline(ci, color="r", ls="--", lw=0.8); ax.axhline(-ci, color="r", ls="--", lw=0.8)
        ax.axhline(0, color="grey", lw=0.6)
        ax.set_title(f"SF1 Return autocorrelation — {front} (should be ~0)")
        ax.set_xlabel("lag (bars)"); ax.set_ylabel("ACF"); _save(fig, figs, "sf_return_acf.png")

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(lags, facts["acf_abs_returns"], marker=".", label="ACF |r|")
        ax.plot(lags, facts["acf_sq_returns"], marker=".", label="ACF r²")
        ax.axhline(ci, color="r", ls="--", lw=0.8); ax.axhline(0, color="grey", lw=0.6)
        ax.set_title(f"SF3 Volatility clustering — {front} (positive, slow decay)")
        ax.set_xlabel("lag (bars)"); ax.set_ylabel("ACF"); ax.legend()
        _save(fig, figs, "sf_volatility_clustering.png")

    r = rets.replace([np.inf, -np.inf], np.nan).dropna()
    if len(r) > 50:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(r, bins=120, density=True, alpha=0.6, label="returns")
        xs = np.linspace(r.min(), r.max(), 200)
        ax.plot(xs, np.exp(-0.5 * ((xs - r.mean()) / r.std()) ** 2) / (r.std() * np.sqrt(2 * np.pi)),
                "r-", lw=1.2, label="normal")
        ax.set_yscale("log")
        # clip x to the bulk (1st-99th pct, padded) and floor y so tails show as
        # excess mass ABOVE the normal curve, not as an underflowing empty axis.
        lo, hi = r.quantile(0.005), r.quantile(0.995)
        pad = (hi - lo) * 0.6
        ax.set_xlim(lo - pad, hi + pad)
        counts, _ = np.histogram(r, bins=120, density=True)
        ax.set_ylim(max(counts.min(), 1e-2), counts.max() * 2)
        ax.set_xlabel("1-min log return")
        ax.set_title(f"SF2 Return distribution (log y) — {front}, excess kurt={facts['excess_kurtosis']:.1f}, Hill α={facts['hill_alpha']:.2f}")
        ax.legend(); _save(fig, figs, "sf_return_distribution.png")

    agg = sf.aggregational_gaussianity(b.set_index("bar_start")["close"])
    if not agg.empty:
        fig, ax = plt.subplots(figsize=(8, 4)); ax.plot(agg["horizon"], agg["excess_kurtosis"], marker="o")
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_title(f"SF4 Aggregational Gaussianity — {front} (kurtosis -> 0)")
        ax.set_xlabel("aggregation horizon (bars)"); ax.set_ylabel("excess kurtosis")
        _save(fig, figs, "sf_aggregational_gaussianity.png")
        for _, row in agg.iterrows():
            summary_rows.append({"metric": f"excess_kurt_h{int(row['horizon'])}",
                                 "value": round(row["excess_kurtosis"], 3)})

    trades_path = cfg.processed_dir / "ng_trades.parquet"
    if trades_path.exists():
        tr = pd.read_parquet(trades_path, columns=["symbol", "side", "degraded"])
        tr = tr[(tr["symbol"] == front) & (~tr.get("degraded", False))]
        sign_acf = sf.sign_autocorrelation(tr["side"], max_lag=100)
        if np.isfinite(sign_acf).any():
            lags = np.arange(1, len(sign_acf) + 1)
            fig, ax = plt.subplots(figsize=(10, 4)); ax.plot(lags, sign_acf, marker=".", ms=3)
            ax.axhline(0, color="grey", lw=0.6)
            ax.set_title(f"SF5 Order-sign autocorrelation — {front} (long memory)")
            ax.set_xlabel("lag (trades)"); ax.set_ylabel("ACF of aggressor sign")
            _save(fig, figs, "sf_sign_autocorrelation.png")
            summary_rows.append({"metric": "sign_acf_lag1", "value": round(float(sign_acf[0]), 3)})
            summary_rows.append({"metric": "sign_acf_lag50",
                                 "value": round(float(sign_acf[min(49, len(sign_acf) - 1)]), 3)})
    else:
        print("  skip SF5: no trades parquet")

    metrics_path = cfg.processed_dir / "ng_orderbook_metrics.parquet"
    if metrics_path.exists():
        mm = pd.read_parquet(metrics_path, columns=["symbol", "ts", "mid"])
        mm = mm[mm["symbol"] == front].dropna(subset=["ts", "mid"])
        vs = sf.volatility_signature(mm["mid"], mm["ts"])
        if not vs.empty:
            fig, ax = plt.subplots(figsize=(8, 4)); ax.plot(vs["interval_s"], vs["rv_per_hour"], marker="o")
            ax.set_xscale("log")
            ax.set_title(f"SF6 Volatility signature — {front} (noise inflates high-freq RV)")
            ax.set_xlabel("sampling interval (s, log)"); ax.set_ylabel("realized variance / hour")
            _save(fig, figs, "sf_volatility_signature.png")
    else:
        print("  skip SF6: no orderbook metrics parquet")

    tables.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary_rows).to_csv(tables / "stylized_facts_summary.csv", index=False)
    print(f"Wrote {tables/'stylized_facts_summary.csv'}")
    if "excess_kurtosis" in facts:
        print(f"  excess kurtosis={facts['excess_kurtosis']:.2f}, "
              f"Hill alpha={facts['hill_alpha']:.2f}, JB={facts['jarque_bera']:.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
