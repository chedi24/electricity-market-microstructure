"""Cross-zone coupling features from two order books' standardized samples.

Inputs are two per-zone frames on the standard schema (ts, mid, spread, and
optionally bid_sz_1/ask_sz_1 depth). All features are computed on a common
resampled grid using TRAILING windows only (causal: the feature at time t uses
data up to t). Five features, each tied to a mechanism:

  ret_corr       rolling correlation of returns          (coupled books co-move)
  log_price_gap  |log mid_A - log mid_B|                 (coupled books cannot
                                                          sustain a price gap)
  gap_vol        rolling std of the log price gap        (gap stability)
  depth_logratio log(total top depth A / B)              (liquidity migration;
                                                          'liquidity vanishes
                                                          from France')
  vol_ratio      rolling std(ret_A)/std(ret_B)           (impact/fragility
                                                          asymmetry proxy)
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _grid(df: pd.DataFrame, cols: list[str], freq: str) -> pd.DataFrame:
    d = df.dropna(subset=["ts"]).copy()
    d["ts"] = pd.to_datetime(d["ts"], utc=True)
    d = d.set_index("ts").sort_index()
    keep = [c for c in cols if c in d.columns]
    return d[keep].resample(freq).last()


def compute_features(zone_a: pd.DataFrame, zone_b: pd.DataFrame,
                     freq: str = "60s", window: int = 60) -> pd.DataFrame:
    """Causal cross-zone features on a common grid. window in grid steps."""
    cols = ["mid", "spread", "bid_sz_1", "ask_sz_1"]
    a = _grid(zone_a, cols, freq)
    b = _grid(zone_b, cols, freq)
    j = a.join(b, lsuffix="_a", rsuffix="_b", how="inner")
    if j.empty:
        return pd.DataFrame()

    ra = np.log(j["mid_a"]).diff()
    rb = np.log(j["mid_b"]).diff()
    minp = max(10, window // 4)

    out = pd.DataFrame(index=j.index)
    out["ret_corr"] = ra.rolling(window, min_periods=minp).corr(rb)
    gap = (np.log(j["mid_a"]) - np.log(j["mid_b"])).abs()
    out["log_price_gap"] = gap
    out["gap_vol"] = gap.rolling(window, min_periods=minp).std()
    if {"bid_sz_1_a", "ask_sz_1_a", "bid_sz_1_b", "ask_sz_1_b"} <= set(j.columns):
        da = (j["bid_sz_1_a"].fillna(0) + j["ask_sz_1_a"].fillna(0))
        db = (j["bid_sz_1_b"].fillna(0) + j["ask_sz_1_b"].fillna(0))
        out["depth_logratio"] = np.log(da.where(da > 0) / db.where(db > 0))
    sa = ra.rolling(window, min_periods=minp).std()
    sb = rb.rolling(window, min_periods=minp).std()
    out["vol_ratio"] = sa / sb.where(sb > 0)
    out.index.name = "ts"
    return out
