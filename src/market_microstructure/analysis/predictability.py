"""Out-of-sample test of order-book predictive signals.

Question: do book features at time t (OFI, top-of-book imbalance, microprice
deviation) predict the mid-price return over the next horizon? The ONLY honest
measure is out-of-sample: fit/inspect on a build period, then evaluate once on a
held-out later period. In-sample structure is nearly always findable and
nearly always an illusion (cf. the OFI result: ~0.20 contemporaneous, ~0.01
next-step). A signal counts only if it survives out-of-sample.

No look-ahead: features use information up to t; the target is the strictly
future return (t -> t+h). Backtest sign-accuracy and a spread-cost-adjusted
return are reported for the test period only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """df: one symbol's metrics sorted by ts, with mid and (optionally) ofi,
    top_imbalance, microprice. Returns frame with feature columns + ts + mid."""
    d = df.dropna(subset=["ts", "mid"]).sort_values("ts").reset_index(drop=True).copy()
    feats = {}
    if "ofi" in d.columns:
        feats["ofi"] = d["ofi"].fillna(0.0)
    if "top_imbalance" in d.columns:
        feats["imbalance"] = d["top_imbalance"].fillna(0.0)
    if "microprice" in d.columns:
        feats["micro_dev"] = (d["microprice"] - d["mid"]).fillna(0.0)
    out = d[["ts", "mid"]].copy()
    for k, v in feats.items():
        out[k] = v.to_numpy()
    return out


def forward_return(mid: pd.Series, ts: pd.Series, horizon_s: float) -> np.ndarray:
    """Strictly-future log return mid(t->t+h) via backward-safe lookup; NaN if no
    sample at/after t+h within a tolerance (no look-ahead, no fabrication)."""
    t = pd.DatetimeIndex(ts).as_unit("ns").asi8.astype(np.int64)
    m = mid.to_numpy(float)
    target_ns = t + int(horizon_s * 1e9)
    j = np.searchsorted(t, target_ns, side="left")
    fut = np.full(len(t), np.nan)
    ok = j < len(t)
    # require the found sample within 2x horizon to avoid jumping across gaps
    within = np.zeros(len(t), bool)
    within[ok] = (t[j[ok]] - target_ns[ok]) <= int(horizon_s * 1e9)
    sel = ok & within
    fut[sel] = np.log(m[j[sel]] / m[sel])
    return fut


def evaluate(df: pd.DataFrame, horizons=(10, 30, 60), test_frac: float = 0.25,
             tick_cost: float = 0.001) -> pd.DataFrame:
    """Build/test split in time. For each feature x horizon, report in-sample and
    out-of-sample correlation(feature_t, forward_return), plus OOS sign accuracy
    and a spread-cost-adjusted mean return of the sign strategy."""
    f = build_features(df)
    feat_cols = [c for c in f.columns if c not in ("ts", "mid")]
    if not feat_cols or len(f) < 1000:
        return pd.DataFrame()
    n = len(f)
    cut = int(n * (1 - test_frac))
    med_mid = float(np.nanmedian(f["mid"].to_numpy()))
    cost_ret = tick_cost / med_mid if med_mid > 0 else float("nan")  # one tick in return units
    rows = []
    for h in horizons:
        fr = forward_return(f["mid"], f["ts"], h)
        for c in feat_cols:
            x = f[c].to_numpy(float)
            valid = np.isfinite(fr) & np.isfinite(x)
            vi, vo = valid.copy(), valid.copy()
            vi[cut:] = False  # in-sample = build period
            vo[:cut] = False  # out-of-sample = held-out test period
            if vi.sum() < 200 or vo.sum() < 200:
                continue
            ic_in = np.corrcoef(x[vi], fr[vi])[0, 1]
            ic_out = np.corrcoef(x[vo], fr[vo])[0, 1]
            # Orient position by IN-SAMPLE IC sign (no look-ahead), apply OOS.
            orient = 1.0 if ic_in >= 0 else -1.0
            xo, fro = x[vo], fr[vo]
            pos = orient * np.sign(xo)
            # Directional accuracy only where the market actually moved (forward
            # return != 0); zero-return samples are uninformative for direction.
            moved = fro != 0
            frac_zero = float(np.mean(~moved))
            cond_acc = float(np.mean(np.sign(fro[moved]) == pos[moved])) if moved.sum() else float("nan")
            gross_edge = float(np.mean(pos * fro))           # gross per-trade return
            net_edge = gross_edge - cost_ret                  # after paying ~1 tick to cross
            rows.append({
                "feature": c, "horizon_s": h,
                "ic_in_sample": round(float(ic_in), 4),
                "ic_out_sample": round(float(ic_out), 4),
                "oos_dir_acc_moved": round(cond_acc, 4),
                "frac_zero_fwd": round(frac_zero, 3),
                "oos_gross_edge": gross_edge,
                "cost_per_trade": cost_ret,
                "net_edge_after_cost": net_edge,
                "tradable": bool(net_edge > 0),
                "n_test": int(vo.sum()),
            })
    return pd.DataFrame(rows)
