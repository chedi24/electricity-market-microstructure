"""Classical stylized-facts checklist for returns and order flow (numpy/pandas only)."""
from __future__ import annotations
import numpy as np
import pandas as pd


def acf(x, max_lag: int = 50) -> np.ndarray:
    a = np.asarray(x, dtype=float); a = a[~np.isnan(a)]; n = len(a)
    if n < 3:
        return np.full(max_lag, np.nan)
    a = a - a.mean(); denom = np.dot(a, a)
    if denom <= 0:
        return np.full(max_lag, np.nan)
    out = np.full(max_lag, np.nan)
    for k in range(1, min(max_lag, n - 1) + 1):
        out[k - 1] = np.dot(a[:-k], a[k:]) / denom
    return out


def hill_tail_index(returns, tail_frac: float = 0.05) -> float:
    r = np.abs(np.asarray(returns, dtype=float)); r = r[np.isfinite(r) & (r > 0)]
    if len(r) < 50:
        return float("nan")
    r.sort(); k = max(10, int(len(r) * tail_frac)); tail = r[-k:]; x_min = tail[0]
    if x_min <= 0:
        return float("nan")
    return float(1.0 / np.mean(np.log(tail / x_min)))


def return_facts(returns, max_lag: int = 50) -> dict:
    r = pd.Series(returns).replace([np.inf, -np.inf], np.nan).dropna(); n = len(r)
    if n < 10:
        return {"n": n}
    skew = float(r.skew()); exk = float(r.kurt())
    jb = float(n / 6.0 * (skew ** 2 + (exk ** 2) / 4.0))
    return {
        "n": n, "mean": float(r.mean()), "std": float(r.std()), "skew": skew,
        "excess_kurtosis": exk, "jarque_bera": jb, "hill_alpha": hill_tail_index(r),
        "acf_returns": acf(r, max_lag), "acf_abs_returns": acf(r.abs(), max_lag),
        "acf_sq_returns": acf(r ** 2, max_lag),
    }


def aggregational_gaussianity(close, horizons=(1, 2, 5, 15, 30, 60)) -> pd.DataFrame:
    c = pd.Series(close).dropna(); rows = []
    for h in horizons:
        if len(c) <= h + 2:
            continue
        lr = np.log(c).diff(h).dropna()
        if len(lr) < 10:
            continue
        rows.append({"horizon": h, "n": len(lr), "excess_kurtosis": float(lr.kurt())})
    return pd.DataFrame(rows)


def sign_autocorrelation(sides, max_lag: int = 100) -> np.ndarray:
    s = pd.Series(sides).astype("string").map({"B": 1.0, "A": -1.0}).dropna()
    return acf(s.to_numpy(), max_lag)


def volatility_signature(mid, ts, freqs=("1s", "2s", "5s", "10s", "30s", "60s", "300s")) -> pd.DataFrame:
    df = pd.DataFrame({"ts": pd.to_datetime(ts, utc=True), "mid": pd.to_numeric(mid, errors="coerce")})
    df = df.dropna().set_index("ts").sort_index()
    if df.empty:
        return pd.DataFrame()
    rows = []
    for f in freqs:
        s = df["mid"].resample(f).last().dropna()
        if len(s) < 10:
            continue
        lr = np.log(s).diff().dropna(); secs = pd.Timedelta(f).total_seconds()
        rows.append({"freq": f, "interval_s": secs, "n": len(lr),
                     "rv_per_hour": float((lr ** 2).mean() * (3600.0 / secs))})
    return pd.DataFrame(rows)
