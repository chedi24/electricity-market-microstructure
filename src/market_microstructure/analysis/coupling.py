"""Cross-book coupling signals between two related order books.

Prototype of the France-Germany coupling methodology, built to run on any two
linked contracts (here, adjacent natural-gas maturities as a structural
analogue). All measures use RETURNS (first differences of mid), never price
levels: levels are non-stationary and co-move through shared drift, which would
produce a spurious correlation near 1. Returns isolate the genuine co-movement.

Signals:
  rolling_return_correlation : how tightly the two books co-move, over time
                               (the coupling-state series: high = coupled).
  lead_lag                   : cross-correlation of returns at +/- lags; which
                               book leads price discovery.
  spread_comovement          : rolling correlation of the two quoted spreads
                               (shared liquidity conditions).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def aligned_returns(mid_a: pd.DataFrame, mid_b: pd.DataFrame, freq: str = "10s") -> pd.DataFrame:
    """Resample two (ts, mid) frames to a common grid and return log returns.

    Returns a frame indexed by time with columns r_a, r_b (NaNs dropped). Using
    a coarser grid than the 1s raw sampling reduces microstructure-noise
    domination of the correlation.
    """
    def _series(df):
        s = (df.dropna(subset=["ts", "mid"])
               .assign(ts=lambda d: pd.to_datetime(d["ts"], utc=True))
               .set_index("ts").sort_index()["mid"]
               .resample(freq).last())
        return np.log(s).diff()
    ra, rb = _series(mid_a).rename("r_a"), _series(mid_b).rename("r_b")
    out = pd.concat([ra, rb], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    return out


def rolling_return_correlation(ret: pd.DataFrame, window: int = 180) -> pd.Series:
    """Rolling Pearson correlation of r_a, r_b. window in samples (180*10s = 30min)."""
    if ret.empty:
        return pd.Series(dtype=float)
    return ret["r_a"].rolling(window, min_periods=max(20, window // 4)).corr(ret["r_b"])


def lead_lag(ret: pd.DataFrame, max_lag: int = 30) -> tuple[pd.DataFrame, dict]:
    """Cross-correlation ccf(k) = corr(r_a[t], r_b[t+k]) for k in [-max_lag, max_lag].

    Peak at k>0 => a leads b (b's future move tracks a's present move).
    Returns (table[lag, ccf], summary). Returns are stationary so this is a
    well-posed lead-lag, not a spurious-trend artifact.
    """
    if ret.empty or len(ret) < max_lag * 3:
        return pd.DataFrame(columns=["lag", "ccf"]), {}
    a = ret["r_a"].to_numpy(); b = ret["r_b"].to_numpy()
    a = (a - a.mean()); b = (b - b.mean())
    denom = np.sqrt((a @ a) * (b @ b))
    rows = []
    for k in range(-max_lag, max_lag + 1):
        if k >= 0:
            v = a[: len(a) - k] @ b[k:]
        else:
            v = a[-k:] @ b[: len(b) + k]
        rows.append({"lag": k, "ccf": float(v / denom) if denom > 0 else np.nan})
    tbl = pd.DataFrame(rows)
    peak = tbl.loc[tbl["ccf"].abs().idxmax()]
    leader = "a" if peak["lag"] > 0 else ("b" if peak["lag"] < 0 else "contemporaneous")
    summary = {"peak_lag": int(peak["lag"]), "peak_ccf": float(peak["ccf"]),
               "contemporaneous_ccf": float(tbl.loc[tbl["lag"] == 0, "ccf"].iloc[0]),
               "leader": leader}
    return tbl, summary


def spread_comovement(spr_a: pd.DataFrame, spr_b: pd.DataFrame,
                      freq: str = "10s", window: int = 180) -> pd.Series:
    """Rolling correlation of the two quoted spreads on a common grid."""
    def _series(df):
        return (df.dropna(subset=["ts", "spread"])
                  .assign(ts=lambda d: pd.to_datetime(d["ts"], utc=True))
                  .set_index("ts").sort_index()["spread"]
                  .resample(freq).last())
    sa, sb = _series(spr_a).rename("s_a"), _series(spr_b).rename("s_b")
    j = pd.concat([sa, sb], axis=1).dropna()
    if j.empty:
        return pd.Series(dtype=float)
    return j["s_a"].rolling(window, min_periods=max(20, window // 4)).corr(j["s_b"])
