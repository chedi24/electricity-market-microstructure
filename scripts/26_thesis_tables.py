#!/usr/bin/env python
"""26 - Produce the summary tables the thesis needs, from existing outputs.

This is pure post-processing: it re-reads tables that a previous run already
wrote and does NOT reconstruct any books, so it is cheap and needs no access
to the raw feed.

Inputs (only the first is required):
  validation_csv   per-contract validation table. Needs columns
                   contract_id, n_rows, crossed_fraction, n_one_sided, and
                   n_large_gaps. This is the file written alongside the
                   order-book summary.
  --widening       optional per-contract CSV with the gate- and
                   terminal-widening ratios, i.e. columns contract_id,
                   gate_widening_ratio, terminal_widening. Produced by
                   book_metrics.gate_closure_widening.
  --summary        optional per-contract order-book summary (contract_id,
                   median_spread, ...) so that headline statistics can be
                   reported per quality tier.

Outputs, written to reports/tables/:
  thesis_tab_tiers.csv        quality-tier partition with per-tier medians
  thesis_tab_widening.csv     distribution of the two widening ratios
  thesis_tab_per_tier.csv     headline statistics repeated per tier

Run:  python scripts/26_thesis_tables.py <validation.csv> \
          [--widening widening.csv] [--summary summary.csv]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from market_microstructure.analysis.tiered_results import join_tier, tier_summary
from market_microstructure.config import load_config
from market_microstructure.orderbook.quality import quality_report, tier_counts

QUANTILES = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]


def _tier_table(tiers: pd.DataFrame) -> pd.DataFrame:
    """Table 2.1: contracts, median crossed/one-sided, share of states."""
    total_states = tiers["n_rows"].sum()
    rows = []
    for tier in ("good", "usable", "rejected"):
        g = tiers[tiers["quality_tier"] == tier]
        rows.append({
            "tier": tier,
            "contracts": int(len(g)),
            "median_crossed_fraction": float(g["crossed_fraction"].median()) if len(g) else np.nan,
            "median_one_sided_fraction": float(g["one_sided_fraction"].median()) if len(g) else np.nan,
            "share_of_states": float(g["n_rows"].sum() / total_states) if total_states else np.nan,
        })
    rows.append({
        "tier": "total", "contracts": int(len(tiers)),
        "median_crossed_fraction": float(tiers["crossed_fraction"].median()),
        "median_one_sided_fraction": float(tiers["one_sided_fraction"].median()),
        "share_of_states": 1.0,
    })
    return pd.DataFrame(rows)


def _rejection_reasons(tiers: pd.DataFrame) -> pd.DataFrame:
    """Which criterion actually does the rejecting. A contract can fail more
    than one, so shares need not sum to the rejected count."""
    r = tiers[tiers["quality_tier"] == "rejected"]
    if r.empty:
        return pd.DataFrame(columns=["reason", "contracts"])
    return pd.DataFrame([
        {"reason": "crossed_fraction >= 0.02", "contracts": int((r["crossed_fraction"] >= 0.02).sum())},
        {"reason": "one_sided_fraction >= 0.005", "contracts": int((r["one_sided_fraction"] >= 0.005).sum())},
        {"reason": "fewer than 1000 states", "contracts": int((r["n_rows"] < 1000).sum())},
        {"reason": "has a large gap", "contracts": int(r["has_large_gap"].sum())},
        {"reason": "rejected (any reason)", "contracts": int(len(r))},
    ])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("validation_csv")
    ap.add_argument("--widening", default=None)
    ap.add_argument("--summary", default=None)
    args = ap.parse_args()

    cfg = load_config()
    cfg.tables_dir.mkdir(parents=True, exist_ok=True)

    # ---- quality tiers (Table 2.1) --------------------------------------
    validation = pd.read_csv(args.validation_csv)
    tiers = quality_report(validation)
    tab = _tier_table(tiers)
    tab.to_csv(cfg.tables_dir / "thesis_tab_tiers.csv", index=False)

    print("=== Table 2.1: quality tiers ===")
    print(tab.to_string(index=False))
    print("\ntier counts:", dict(tier_counts(tiers)))
    print("\nwhy contracts are rejected:")
    print(_rejection_reasons(tiers).to_string(index=False))

    # the bimodality claim in the text, stated as quantiles
    print("\ncrossed_fraction quantiles across all contracts:")
    print(tiers["crossed_fraction"].quantile(QUANTILES).round(6).to_string())

    # ---- widening distributions (Chapter 4) -----------------------------
    if args.widening:
        w = pd.read_csv(args.widening)
        rows = []
        for col in ("gate_widening_ratio", "terminal_widening"):
            if col not in w.columns:
                continue
            s = w[col].replace([np.inf, -np.inf], np.nan).dropna()
            rows.append({
                "statistic": col, "n_contracts": int(len(s)),
                "share_above_one": float((s > 1).mean()),
                **{f"q{int(q*100):02d}": float(s.quantile(q)) for q in QUANTILES},
            })
        wd = pd.DataFrame(rows)
        wd.to_csv(cfg.tables_dir / "thesis_tab_widening.csv", index=False)
        print("\n=== Chapter 4: widening-ratio distributions ===")
        print(wd.to_string(index=False))

        # per-tier robustness: does the widening result survive tier selection?
        wt = join_tier(w, tiers)
        cols = [c for c in ("gate_widening_ratio", "terminal_widening") if c in wt.columns]
        if cols:
            pt = tier_summary(wt, metric_cols=cols)
            pt.to_csv(cfg.tables_dir / "thesis_tab_per_tier.csv", index=False)
            print("\n=== widening by quality tier (robustness) ===")
            print(pt.to_string(index=False))

    # ---- headline statistics per tier -----------------------------------
    if args.summary:
        s = pd.read_csv(args.summary)
        st = join_tier(s, tiers)
        num = [c for c in st.select_dtypes(include=[np.number]).columns
               if c not in ("contract_id", "n_rows")]
        pt = tier_summary(st, metric_cols=num)
        pt.to_csv(cfg.tables_dir / "thesis_tab_per_tier_summary.csv", index=False)
        print("\n=== headline statistics per tier ===")
        print(pt.to_string(index=False))

    print(f"\nWrote tables to {cfg.tables_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
