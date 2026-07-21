#!/usr/bin/env python
"""22 — Repeat headline statistics separately for each quality tier (item 3).

Joins the quality tiers from script 20 onto one or more per-contract
results tables (e.g. epex_orderbook_summary.csv, stylized_facts_summary.csv,
predictability_summary.csv) and reports median/mean/n per (tier, metric).
Also prints, for every numeric metric, the ratio of the 'usable' and
'rejected' tier medians to the 'good' tier median -- if that ratio is close
to 1, the result is robust to reconstruction quality; if it is far from 1,
part of the headline number was likely a quality artefact.

Run:  python scripts/22_tiered_summary.py <quality_tiers.csv> <results.csv> [results2.csv ...]
"""
from __future__ import annotations

import sys

import pandas as pd

from market_microstructure.analysis.tiered_results import (
    compare_tiers, join_tier, tier_summary,
)
from market_microstructure.config import load_config


def main() -> int:
    if len(sys.argv) < 3:
        print("Usage: python scripts/22_tiered_summary.py <quality_tiers.csv> "
              "<results.csv> [results2.csv ...]", file=sys.stderr)
        return 1

    tiers = pd.read_csv(sys.argv[1])
    cfg = load_config()
    cfg.tables_dir.mkdir(parents=True, exist_ok=True)
    all_summaries = []

    for results_path in sys.argv[2:]:
        results = pd.read_csv(results_path)
        name = results_path.split("/")[-1].removesuffix(".csv")
        print(f"\n=== {name} ===")
        try:
            joined = join_tier(results, tiers)
        except KeyError as e:
            print(f"  skip: {e}", file=sys.stderr)
            continue

        summary = tier_summary(joined)
        summary.insert(0, "table", name)
        all_summaries.append(summary)
        print(summary.to_string(index=False))

        print("\n  ratio to 'good' tier (close to 1 = robust; far = quality artefact):")
        for metric in summary["metric"].unique():
            try:
                cmp = compare_tiers(summary[summary["metric"] == metric], metric)
            except ValueError:
                continue
            for _, row in cmp.iterrows():
                if row["quality_tier"] != "good":
                    print(f"    {metric:32s} {row['quality_tier']:10s} "
                         f"ratio={row['ratio_to_reference']:.3f}")

    if all_summaries:
        out = pd.concat(all_summaries, ignore_index=True)
        dst = cfg.tables_dir / "tiered_headline_summary.csv"
        out.to_csv(dst, index=False)
        print(f"\nWrote {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
