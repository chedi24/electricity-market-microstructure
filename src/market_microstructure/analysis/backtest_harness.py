"""Walk-forward backtest harness for the FR/DE_LU decoupling-forecast strategy.

Synthetic-first: runs against two_zone_sim so the plumbing (walk-forward split,
two-headed forecaster, cost model, PnL accounting, QR report) is validated with
truth known BEFORE real XBID data arrives. When real data lands the same
`walk_forward` runs unchanged; only the data source swaps.

Strategy shape (from the backtest brief).
  Instrument   : matched cross-zone position, one leg long / one leg short.
  Signal head 1: P(decoupled) at t, from `decoupling_model` on cross-zone
                 features. Gates whether we take a position at all.
  Signal head 2: P(long A outperforms B next period), a second logistic on the
                 same features. Directional selector.
  Position     : (+1, -1) if p_dec>threshold and p_dir>0.5;
                 (-1, +1) if p_dec>threshold and p_dir<0.5; else flat.
  Cost         : per turnover per leg = half of that leg's observed spread + a
                 fixed EUR/MWh fee (EPEX-style; verify against real terms).
  PnL          : pos * (mid[t+1] - mid[t]) on each leg, EUR/MWh per MW held.
                 Position at t is executed at t and held to t+1 (no look-ahead).

Everything is causal: features from the feature module are already trailing-only
windows; targets are shifted forward; standardization uses train-window stats
only; refits use only the trailing train window at each refit boundary.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .coupling_features import compute_features
from .decoupling_model import _sigmoid, fit_logistic

FEATURE_COLS = ("ret_corr", "log_price_gap", "gap_vol", "depth_logratio", "vol_ratio")


@dataclass
class BacktestConfig:
    freq: str = "60s"
    feature_window: int = 60
    train_periods: int = 4000
    refit_every: int = 500
    p_decouple_threshold: float = 0.5
    hedge_fee_per_mwh: float = 0.045    # EUR/MWh per leg per turnover (placeholder)
    # position-rule knobs added to control whipsaw:
    direction_confidence: float = 0.0   # half-width of neutral band around 0.5 on
                                        # the direction head. 0 = flip at p=0.5;
                                        # 0.1 = require p>0.6 or p<0.4.
    min_hold_periods: int = 1           # minimum periods a non-flat position is
                                        # held before it may be reversed or closed.
                                        # 1 = no hysteresis (change every period).


def _prepare(zone_a: pd.DataFrame, zone_b: pd.DataFrame,
             state: pd.Series, cfg: BacktestConfig) -> pd.DataFrame:
    """Build the aligned feature/target frame on a single common grid."""
    feats = compute_features(zone_a, zone_b, freq=cfg.freq, window=cfg.feature_window)

    def _resample(df):
        return (df.assign(ts=lambda d: pd.to_datetime(d["ts"], utc=True))
                  .set_index("ts").sort_index()[["mid", "spread"]]
                  .resample(cfg.freq).last())
    a = _resample(zone_a); b = _resample(zone_b)

    g = feats.copy()
    g["mid_a"], g["mid_b"] = a["mid"], b["mid"]
    g["spread_a"], g["spread_b"] = a["spread"], b["spread"]

    # forward returns on each leg; shift(-1) so row t sees the return from t to t+1
    g["ret_a_fwd"] = g["mid_a"].diff().shift(-1)
    g["ret_b_fwd"] = g["mid_b"].diff().shift(-1)

    # supervised targets (both shifted so row t depends only on strictly future data)
    g["y_decouple"] = state.reindex(g.index, method="ffill").astype(float)
    g["y_long_a"] = (g["ret_a_fwd"] > g["ret_b_fwd"]).astype(float)

    return g.dropna()


def _apply_min_hold(raw: np.ndarray, min_hold: int) -> np.ndarray:
    """Once a non-flat position opens, lock it for `min_hold` periods before it
    may change again. min_hold=1 is a pass-through (no hysteresis)."""
    if min_hold <= 1:
        return raw
    out = np.zeros_like(raw)
    current = 0.0
    hold_left = 0
    for i, want in enumerate(raw):
        if hold_left > 0:
            out[i] = current
            hold_left -= 1
            continue
        if want != current:
            current = float(want)
            hold_left = min_hold - 1 if current != 0.0 else 0
        out[i] = current
    return out


def _fit_and_predict(X_train: np.ndarray, y_train: np.ndarray,
                     X_test: np.ndarray) -> np.ndarray:
    """Standardize with TRAIN stats only, add intercept, fit logistic, predict."""
    mu = X_train.mean(axis=0); sd = X_train.std(axis=0)
    sd[sd == 0] = 1.0
    Xs_tr = np.column_stack([np.ones(len(X_train)), (X_train - mu) / sd])
    Xs_te = np.column_stack([np.ones(len(X_test)), (X_test - mu) / sd])
    beta = fit_logistic(Xs_tr, y_train)
    return _sigmoid(Xs_te @ beta)


def walk_forward_forecast(zone_a: pd.DataFrame, zone_b: pd.DataFrame,
                          state: pd.Series,
                          cfg: BacktestConfig | None = None) -> pd.DataFrame:
    """Expensive step: rolling walk-forward refits of both logistic heads.
    Returns the aligned frame with p_decouple and p_long_a filled per row.
    Independent of the position-rule knobs (direction_confidence, min_hold_periods),
    so a grid search over those knobs can reuse ONE forecast pass."""
    cfg = cfg or BacktestConfig()
    g = _prepare(zone_a, zone_b, state, cfg)
    feat_cols = [c for c in FEATURE_COLS if c in g.columns]
    n = len(g)
    if n < cfg.train_periods + cfg.refit_every:
        raise ValueError(f"not enough data: n={n}, need >= "
                         f"{cfg.train_periods + cfg.refit_every}")

    p_dec = np.full(n, np.nan)
    p_dir = np.full(n, np.nan)
    for start in range(cfg.train_periods, n, cfg.refit_every):
        tr = slice(start - cfg.train_periods, start)
        te = slice(start, min(start + cfg.refit_every, n))
        X_tr = g.iloc[tr][feat_cols].to_numpy(float)
        X_te = g.iloc[te][feat_cols].to_numpy(float)
        y_dec = g.iloc[tr]["y_decouple"].to_numpy()
        y_dir = g.iloc[tr]["y_long_a"].to_numpy()
        if len(np.unique(y_dec)) == 2:
            p_dec[te] = _fit_and_predict(X_tr, y_dec, X_te)
        if len(np.unique(y_dir)) == 2:
            p_dir[te] = _fit_and_predict(X_tr, y_dir, X_te)

    g["p_decouple"] = p_dec
    g["p_long_a"] = p_dir
    return g


def apply_position_rule(g_forecast: pd.DataFrame,
                        cfg: BacktestConfig) -> pd.DataFrame:
    """Cheap step: given a forecast frame, apply the position rule and compute
    per-period gross / cost / net PnL. Vectorized apart from the min-hold pass.
    Isolating this lets a grid search over position-rule knobs skip refits."""
    g = g_forecast.copy()
    p_hi = 0.5 + cfg.direction_confidence
    p_lo = 0.5 - cfg.direction_confidence
    direction = np.where(g["p_long_a"] > p_hi, 1.0,
                         np.where(g["p_long_a"] < p_lo, -1.0, 0.0))
    trigger = g["p_decouple"] > cfg.p_decouple_threshold
    raw_pos = np.where(trigger, direction, 0.0).astype(float)
    pos_a = _apply_min_hold(raw_pos, cfg.min_hold_periods)
    g["pos_a"] = pos_a
    g["pos_b"] = -pos_a

    g["gross_pnl"] = g["pos_a"] * g["ret_a_fwd"] + g["pos_b"] * g["ret_b_fwd"]
    dpa = g["pos_a"].diff().abs().fillna(g["pos_a"].abs())
    dpb = g["pos_b"].diff().abs().fillna(g["pos_b"].abs())
    cost_a = dpa * (0.5 * g["spread_a"] + cfg.hedge_fee_per_mwh)
    cost_b = dpb * (0.5 * g["spread_b"] + cfg.hedge_fee_per_mwh)
    g["cost"] = cost_a + cost_b
    g["net_pnl"] = g["gross_pnl"] - g["cost"]
    return g.dropna(subset=["net_pnl"]).copy()


def walk_forward(zone_a: pd.DataFrame, zone_b: pd.DataFrame,
                 state: pd.Series,
                 cfg: BacktestConfig | None = None) -> pd.DataFrame:
    """Convenience: forecast + apply position rule in one call.
    Existing callers keep this entry point unchanged."""
    cfg = cfg or BacktestConfig()
    return apply_position_rule(walk_forward_forecast(zone_a, zone_b, state, cfg), cfg)


def _drawdown(equity: np.ndarray) -> tuple[float, int]:
    """Max drawdown (in equity units, negative) and its duration in periods."""
    peaks = np.maximum.accumulate(equity)
    dd = equity - peaks
    trough = int(np.argmin(dd))
    if dd[trough] >= 0:
        return 0.0, 0
    peak = int(np.argmax(equity[: trough + 1]))
    recover = trough
    peak_level = equity[peak]
    while recover < len(equity) and equity[recover] < peak_level:
        recover += 1
    duration = recover - peak if recover < len(equity) else len(equity) - peak
    return float(dd[trough]), int(duration)


def report(bt: pd.DataFrame, periods_per_year: float,
           column: str = "net_pnl") -> dict:
    """QR-style performance report on a per-period PnL series (EUR/MWh per MW)."""
    r = bt[column].to_numpy()
    n = len(r)
    if n == 0:
        return {"n_periods": 0}
    equity = np.cumsum(r)
    ann = float(periods_per_year)
    mean, sd = float(np.mean(r)), float(np.std(r))
    downside = r[r < 0]
    dsd = float(np.std(downside)) if len(downside) > 5 else float("nan")

    sharpe = mean / sd * np.sqrt(ann) if sd > 0 else float("nan")
    sortino = mean / dsd * np.sqrt(ann) if np.isfinite(dsd) and dsd > 0 else float("nan")

    mdd, mdd_dur = _drawdown(equity)

    # trade-level stats: a "trade" is a period during which a position was held
    active_mask = bt["pos_a"] != 0
    per_trade = r[active_mask.to_numpy()]
    n_turnovers = int((bt["pos_a"].diff().abs() > 0).sum())
    if len(per_trade):
        win_rate = float((per_trade > 0).mean())
        wins = float(per_trade[per_trade > 0].sum())
        losses = -float(per_trade[per_trade < 0].sum())
        profit_factor = wins / losses if losses > 0 else float("inf")
    else:
        win_rate, profit_factor = float("nan"), float("nan")

    return {
        "n_periods": n,
        "cum_pnl_eur_per_mwh": round(float(equity[-1]), 4),
        "gross_pnl": round(float(bt["gross_pnl"].sum()), 4),
        "cost_paid": round(float(bt["cost"].sum()), 4),
        "ann_return_eur_per_mwh": round(mean * ann, 4),
        "ann_vol_eur_per_mwh": round(sd * np.sqrt(ann), 4),
        "sharpe": round(sharpe, 3) if np.isfinite(sharpe) else float("nan"),
        "sortino": round(sortino, 3) if np.isfinite(sortino) else float("nan"),
        "max_drawdown_eur_per_mwh": round(mdd, 4),
        "max_drawdown_periods": mdd_dur,
        "n_turnovers": n_turnovers,
        "n_active_periods": int(active_mask.sum()),
        "time_in_market": round(float(active_mask.mean()), 4),
        "win_rate": round(win_rate, 4) if np.isfinite(win_rate) else float("nan"),
        "profit_factor": round(profit_factor, 4) if np.isfinite(profit_factor) else float("nan"),
    }


def benchmark_pair_hold(bt: pd.DataFrame) -> pd.Series:
    """Always long A, short B, unit position. No refits, no gating; the null
    'do nothing clever' pair-carry benchmark. Same cost model applied."""
    b = bt.copy()
    b["pos_a"] = 1.0; b["pos_b"] = -1.0
    b["gross_pnl"] = b["ret_a_fwd"] - b["ret_b_fwd"]
    # only one turnover at the start when we open the fixed position
    dpa = pd.Series(0.0, index=b.index); dpa.iloc[0] = 1.0
    dpb = dpa.copy()
    fee = 0.045   # keep in sync with default cfg
    b["cost"] = dpa * (0.5 * b["spread_a"] + fee) + dpb * (0.5 * b["spread_b"] + fee)
    b["net_pnl"] = b["gross_pnl"] - b["cost"]
    return b["net_pnl"]
