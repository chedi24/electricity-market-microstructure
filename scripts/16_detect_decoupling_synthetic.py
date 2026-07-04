#!/usr/bin/env python
"""16 — Validate the decoupling detector end-to-end on the synthetic two-zone world.

Chain: simulate a two-zone market with KNOWN coupling regimes -> compute the
five cross-zone features -> fit the logistic detection baseline on the first
75% -> evaluate once on the held-out 25%. Because the truth is known by
construction, this proves the whole pipeline (features + model) can recover a
coupling state before it is pointed at real labels (ENTSO-E) and real books
(XBID).

The same `compute_features` + `detect` calls run unchanged on real data: swap
the simulator for two zone frames and the ENTSO-E label series from script 15.

Run:  python scripts/16_detect_decoupling_synthetic.py
Output: reports/tables/decoupling_detector_synthetic.csv
"""
from __future__ import annotations
import json
import pandas as pd

from market_microstructure.config import load_config
from market_microstructure.analysis.two_zone_sim import simulate
from market_microstructure.analysis.coupling_features import compute_features
from market_microstructure.analysis.decoupling_model import detect


def main() -> int:
    za, zb, state = simulate(n=30000, seed=7)
    print(f"Synthetic two-zone world: {len(za):,} steps, "
          f"{state.mean():.1%} of time decoupled (truth).")

    feats = compute_features(za, zb, freq="60s", window=60)
    print(f"Features computed: {list(feats.columns)} on {len(feats):,} grid points.")

    res = detect(feats, state, test_frac=0.25)
    print(json.dumps(res, indent=2))

    cfg = load_config()
    cfg.tables_dir.mkdir(parents=True, exist_ok=True)
    row = {k: v for k, v in res.items() if k != "coefficients"}
    row.update({f"coef_{k}": v for k, v in res["coefficients"].items()})
    pd.DataFrame([row]).to_csv(cfg.tables_dir / "decoupling_detector_synthetic.csv",
                               index=False)

    print("\nReading the result: auc_out is detection quality on the held-out "
          "period where truth is known. Coefficient signs are the mechanism "
          "check (price gap, vol ratio -> decoupled; return corr, relative "
          "depth -> coupled).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
