#!/usr/bin/env python
"""13 — Out-of-sample predictability test of order-book signals.

Tests whether book features (OFI, top-of-book imbalance, microprice deviation)
at time t predict the next-horizon mid return, with a strict time-based
build/test split. Reports in-sample vs out-of-sample information coefficient,
OOS sign accuracy, and a spread-cost-adjusted return.

A signal is real ONLY if out-of-sample IC ≈ in-sample IC. If OOS IC collapses
to ~0, the in-sample structure was overfitting / contemporaneous noise — the
honest, expected outcome on a liquid market.

Input:  data/processed/ng_orderbook_metrics.parquet
Output: reports/tables/predictability_summary.csv

Run:  python scripts/13_predictability.py
"""
from __future__ import annotations
import sys
import pandas as pd
from market_microstructure.config import load_config
from market_microstructure.analysis import predictability as pr

TICK_COST = 0.001  # one tick; crude round-trip cost proxy for the readout


def main() -> int:
    cfg = load_config()
    path = cfg.processed_dir / "ng_orderbook_metrics.parquet"
    if not path.exists():
        print(f"Missing {path}. Run 07 first.", file=sys.stderr)
        return 1
    df = pd.read_parquet(path)
    front = df["symbol"].value_counts().idxmax()
    d = df[df["symbol"] == front]
    print(f"Predictability test on {front}: {len(d):,} samples")
    print(f"Features available: {[c for c in ('ofi','top_imbalance','microprice') if c in d.columns]}")

    res = pr.evaluate(d, horizons=(10, 30, 60), test_frac=0.25, tick_cost=TICK_COST)
    if res.empty:
        print("No usable features/horizons.", file=sys.stderr)
        return 1

    cfg.tables_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(cfg.tables_dir / "predictability_summary.csv", index=False)

    pd.set_option("display.width", 140)
    show = res[["feature", "horizon_s", "ic_in_sample", "ic_out_sample",
                "oos_dir_acc_moved", "frac_zero_fwd", "oos_gross_edge",
                "cost_per_trade", "net_edge_after_cost", "tradable"]]
    print("\n" + show.to_string(index=False))
    print("\nReading the result:")
    print("  IC: does the feature correlate with FUTURE return, out-of-sample?")
    print("  oos_dir_acc_moved: directional accuracy on samples that actually moved (>0.5 = real edge).")
    print("  net_edge_after_cost: gross edge minus one-tick cost to cross. Tradable only if > 0.")

    best = res.reindex(res["ic_out_sample"].abs().sort_values(ascending=False).index).iloc[0]
    real_ic = abs(best["ic_out_sample"]) > 0.03 and abs(best["ic_out_sample"]) > 0.5 * abs(best["ic_in_sample"])
    any_tradable = bool(res["tradable"].any())
    print("\nVerdict:")
    if real_ic and not any_tradable:
        print(f"  {best['feature']} carries REAL out-of-sample predictive correlation "
              f"(IC {best['ic_out_sample']:.3f}, survives OOS) — but the per-trade edge is "
              f"smaller than the spread cost, so it is NOT tradable. Honest result: genuine "
              f"micro-structure information, no free alpha after costs.")
    elif real_ic and any_tradable:
        print(f"  {best['feature']} shows OOS IC {best['ic_out_sample']:.3f} AND a positive "
              f"net edge after cost. Promising — but stress-test stability across contracts and "
              f"sub-periods BEFORE claiming anything.")
    else:
        print("  No meaningful out-of-sample predictability — consistent with an efficient market.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
