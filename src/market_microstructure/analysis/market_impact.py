"""Market-impact analysis from signed trades and a reconstructed mid-price series.

Two well-defined, defensible measures (no metaorder labelling required):

1. Instantaneous / marginal impact vs trade size.
   For each aggressor-signed trade, impact = sign * (mid(t+h) - mid(t-)).
   Averaged in size bins and fit log-log to estimate the impact exponent lambda:
     impact ~ size**lambda.  lambda ~ 0.5 => square-root-like (concave);
     lambda ~ 1 => linear.  Concavity (lambda < 1) is the classical stylized fact.

2. Price-impact response function R(tau).
   R(tau) = E[ sign_t * (mid(t+tau) - mid(t)) ] over trades, vs horizon tau.
   Rising-then-plateau => permanent impact; rising-then-decaying => transient.

IMPORTANT (do not overclaim): on anonymized data we cannot identify metaorders,
so this is NOT the Almgren/Toth metaorder square-root law. It is single-trade
marginal impact and the trade-sign response function (Bouchaud et al.). State
this limitation in any write-up.

Mid alignment uses a backward/forward search on the sampled mid series, so its
time resolution is limited by the mid sampling frequency (1s here) — another
stated caveat for thin markets later.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def aggressor_sign(side: pd.Series) -> pd.Series:
    """B (buy-initiated) -> +1, A (sell-initiated) -> -1, else NaN."""
    return pd.Series(side, copy=False).astype("string").map({"B": 1.0, "A": -1.0})


def _ns(ts: pd.Series | pd.Index) -> np.ndarray:
    """tz-aware datetimes -> int64 nanoseconds since epoch.

    Force ns: pandas may store datetimes as us (parquet) or ns; asi8 returns the
    index's own unit, so without normalizing, the ns-based horizon offsets below
    would be wrong by 1000x on us-resolution data.
    """
    return np.asarray(pd.DatetimeIndex(ts).as_unit("ns").asi8, dtype=np.int64)


def _lookup_mid(query_ns: np.ndarray, mid_ns: np.ndarray, mid_val: np.ndarray,
                mode: str) -> np.ndarray:
    """Mid value for each query time. mode='backward': last mid with ts<=query;
    mode='forward': first mid with ts>=query. Out-of-range -> NaN."""
    out = np.full(len(query_ns), np.nan)
    if mode == "backward":
        idx = np.searchsorted(mid_ns, query_ns, side="right") - 1
        ok = idx >= 0
    elif mode == "forward":
        idx = np.searchsorted(mid_ns, query_ns, side="left")
        ok = idx < len(mid_ns)
    else:
        raise ValueError(mode)
    out[ok] = mid_val[idx[ok]]
    return out


def per_trade_impact(trades: pd.DataFrame, mid: pd.DataFrame,
                     horizon_s: float = 1.0) -> pd.DataFrame:
    """Per-trade signed marginal impact at a single horizon.

    trades: ts_event, side (aggressor), size.
    mid:    ts, mid  (sorted or not).
    Returns trades with columns: sign, signed_size, mid_before, mid_after, impact.
    """
    t = trades.dropna(subset=["ts_event", "size"]).copy()
    t["sign"] = aggressor_sign(t["side"])
    t = t.dropna(subset=["sign"])
    if t.empty:
        return t.assign(signed_size=[], mid_before=[], mid_after=[], impact=[])

    m = mid.dropna(subset=["ts", "mid"]).sort_values("ts")
    mid_ns = _ns(m["ts"]); mid_val = m["mid"].to_numpy(float)

    q = _ns(t["ts_event"])
    t["mid_before"] = _lookup_mid(q, mid_ns, mid_val, "backward")
    t["mid_after"] = _lookup_mid(q + int(horizon_s * 1e9), mid_ns, mid_val, "backward")
    t["signed_size"] = t["sign"] * t["size"].astype(float)
    t["impact"] = t["sign"] * (t["mid_after"] - t["mid_before"])
    return t.dropna(subset=["impact", "mid_before"])


def impact_vs_size(per_trade: pd.DataFrame, n_bins: int = 25) -> tuple[pd.DataFrame, dict]:
    """Mean impact in size bins + log-log exponent fit.

    Returns (table, fit) where table has size_mean, impact_mean, n per bin and
    fit = {'lambda': exponent, 'intercept':, 'n_bins_used':}.
    """
    df = per_trade.dropna(subset=["impact", "size"]).copy()
    if df.empty:
        return pd.DataFrame(), {}
    df["abs_size"] = df["size"].astype(float)
    # bin by size quantiles so bins are populated
    cap = int(df["abs_size"].quantile(0.99))
    df["bin"] = df["abs_size"].clip(upper=cap).round().astype(int)
    g = df.groupby("bin", observed=True).agg(
        size_mean=("abs_size", "mean"),
        impact_mean=("impact", "mean"),
        n=("impact", "size"),
    ).reset_index(drop=True)
    g = g[g["n"] >= 30].dropna()

    fit: dict = {}
    pos = g[(g["size_mean"] > 0) & (g["impact_mean"] > 0)]
    if len(pos) >= 3:
        x = np.log(pos["size_mean"].to_numpy())
        y = np.log(pos["impact_mean"].to_numpy())
        lam, intercept = np.polyfit(x, y, 1)
        fit = {"lambda": float(lam), "intercept": float(intercept),
               "n_bins_used": int(len(pos))}
    return g, fit


def response_function(trades: pd.DataFrame, mid: pd.DataFrame,
                      lags_s=(1, 2, 5, 10, 30, 60, 120, 300)) -> pd.DataFrame:
    """R(tau) = mean_t sign_t * (mid(t+tau) - mid(t)). Returns lag_s, R, n."""
    t = trades.dropna(subset=["ts_event", "side"]).copy()
    t["sign"] = aggressor_sign(t["side"])
    t = t.dropna(subset=["sign"])
    if t.empty:
        return pd.DataFrame(columns=["lag_s", "R", "n"])

    m = mid.dropna(subset=["ts", "mid"]).sort_values("ts")
    mid_ns = _ns(m["ts"]); mid_val = m["mid"].to_numpy(float)
    q = _ns(t["ts_event"]); sign = t["sign"].to_numpy(float)
    m0 = _lookup_mid(q, mid_ns, mid_val, "backward")

    rows = []
    for lag in lags_s:
        mt = _lookup_mid(q + int(lag * 1e9), mid_ns, mid_val, "backward")
        r = sign * (mt - m0)
        ok = np.isfinite(r)
        if ok.sum() == 0:
            continue
        rows.append({"lag_s": lag, "R": float(np.mean(r[ok])), "n": int(ok.sum())})
    return pd.DataFrame(rows)
