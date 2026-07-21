#!/usr/bin/env python
"""19 — Reconcile the contract manifest against the results table (item 1).

The paper flags a count mismatch: 1,191 report entries vs. an intended
manifest of 1,190 products. This turns that into a concrete list of
contract IDs (missing, extra, or duplicated) rather than a bare count.

Run:  python scripts/19_reconcile_manifest.py <manifest.csv> <results.csv> [--id-col contract_id]
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from market_microstructure.analysis.reconciliation import reconcile
from market_microstructure.config import load_config


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest_csv")
    ap.add_argument("results_csv")
    ap.add_argument("--id-col", default="contract_id")
    args = ap.parse_args()

    manifest = pd.read_csv(args.manifest_csv)
    results = pd.read_csv(args.results_csv)
    if args.id_col not in manifest.columns or args.id_col not in results.columns:
        print(f"Missing '{args.id_col}' column in one of the inputs.", file=sys.stderr)
        return 1

    r = reconcile(manifest, results, args.id_col)
    print(f"Manifest contracts: {r['n_manifest']}")
    print(f"Results contracts:  {r['n_results']}")
    for label, key in [("In results but NOT in manifest", "in_results_not_manifest"),
                       ("In manifest but NOT in results", "in_manifest_not_results"),
                       ("Duplicated IDs in results", "duplicated_in_results")]:
        if r[key]:
            print(f"\n{label} ({len(r[key])}):")
            for i in r[key]:
                print(f"  {i}")
    if not any(r[k] for k in ("in_results_not_manifest", "in_manifest_not_results",
                              "duplicated_in_results")):
        print("\nNo discrepancy found: manifest and results match exactly.")

    cfg = load_config()
    cfg.tables_dir.mkdir(parents=True, exist_ok=True)
    rows = ([{"category": "in_results_not_manifest", "contract_id": i}
             for i in r["in_results_not_manifest"]]
            + [{"category": "in_manifest_not_results", "contract_id": i}
               for i in r["in_manifest_not_results"]]
            + [{"category": "duplicated_in_results", "contract_id": i}
               for i in r["duplicated_in_results"]])
    out = cfg.tables_dir / "manifest_reconciliation.csv"
    pd.DataFrame(rows, columns=["category", "contract_id"]).to_csv(out, index=False)
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
