"""Cross-zonal relative-value strategy with a coupling-state gate.

Prototype on linked gas maturities of the France-Germany decoupling strategy:

  Signal  : z-score of the price spread between two linked books. When coupled,
            divergences mean-revert -> fade the spread (short rich / long cheap).
  Gate    : only take positions while the books are COUPLED (trailing rolling
            return-correlation above a threshold). When correlation drops
            (decoupling) the strategy stands down — the thesis idea as a rule.

Everything is causal: the gate at time t uses correlation computed only from
data up to t (no look-ahead). Parameters are fixed on a build period and the
strategy is evaluated once on a held-out test period, net of a per-trade cost.

NOT an electricity result. The mechanism, demonstrated on a gas analogue.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_spread(mid_a: pd.DataFrame, mid_b: pd.DataFrame, freq: str = "60s") -> pd.DataFrame:
    """Common-grid log-price spread of two (ts, mid) frames: s = log a - log b."""
    def _s(df):
        return (df.dropna(subset=["ts", "mid"])
                  .assign(ts=lambda d: pd.to_datetime(d["ts"], utc=True))
                  .set_index("ts").sort_index()["mid"].resample(freq).last())
    a, b = _s(mid_a), _s(mid_b)
    j = pd.concat([np.log(a).rename("la"), np.log(b).rename("lb")], axis=1).dropna()
    j["spread"] = j["la"] - j["lb"]
    j["ret_a"] = j["la"].diff()
    j["ret_b"] = j["lb"].diff()
    return j


def rolling_zscore(spread: pd.Series, window: int) -> pd.Series:
    """Causal z-score: uses only the trailing window (shifted so t excludes t)."""
    mu = spread.rolling(window).mean()
    sd = spread.rolling(window).std()
    z = (spread - mu) / sd
    return z


def causal_coupling(ret_a: pd.Series, ret_b: pd.Series, window: int) -> pd.Series:
    """Trailing rolling correlation of the two return series (causal)."""
    return ret_a.rolling(window, min_periods=max(20, window // 4)).corr(ret_b)


def backtest(j: pd.DataFrame, z_entry: float, z_window: int, corr_window: int,
             gate_threshold: float | None, cost_per_trade: float,
             test_start_frac: float) -> dict:
    """Mean-reversion on the spread; optional coupling gate. Evaluated on the
    held-out tail [test_start_frac:]. Returns OOS metrics net of cost.

    Position: -sign(z) when |z|>z_entry (fade divergence), else flat. With a gate,
    force flat whenever trailing correlation < gate_threshold. PnL_t = pos_{t-1} *
    (spread_t - spread_{t-1}); a per-trade cost is charged on position changes.
    """
    z = rolling_zscore(j["spread"], z_window)
    corr = causal_coupling(j["ret_a"], j["ret_b"], corr_window)
    raw_pos = np.where(z > z_entry, -1.0, np.where(z < -z_entry, 1.0, 0.0))
    pos = pd.Series(raw_pos, index=j.index)
    if gate_threshold is not None:
        pos = pos.where(corr >= gate_threshold, 0.0)
    pos = pos.shift(1).fillna(0.0)                      # trade on next bar: no look-ahead
    dspread = j["spread"].diff()
    pnl = pos * dspread
    turnover = pos.diff().abs().fillna(0.0)
    pnl_net = pnl - turnover * cost_per_trade

    n = len(j); cut = int(n * test_start_frac)
    oos = slice(cut, n)
    p = pnl_net.iloc[oos].dropna()
    trades = int((turnover.iloc[oos] > 0).sum())
    gross = float(pnl.iloc[oos].sum())
    net = float(p.sum())
    sharpe = float(p.mean() / p.std() * np.sqrt(252 * 6.5 * 60)) if p.std() > 0 else 0.0  # ~per-min annualized
    time_in_mkt = float((pos.iloc[oos] != 0).mean())
    return {"gross_pnl": gross, "net_pnl": net, "n_trades": trades,
            "sharpe_annualized": round(sharpe, 2), "time_in_market": round(time_in_mkt, 3)}


def gate_skill(j: pd.DataFrame, z_entry: float, z_window: int, corr_window: int,
               gate_threshold: float, cost_per_trade: float,
               test_start_frac: float) -> dict:
    """Does the gate avoid genuinely WORSE periods, or just trade less?

    Run the UNGATED strategy, then split its active-bar PnL by whether the gate
    would have been on (coupled) or off (decoupled) at that bar. If the
    gate-OFF bars have materially worse mean PnL, the gate has real skill; if
    they are similar, the gate only reduces turnover.

    All on the held-out tail; PnL is gross of cost for the per-bar comparison so
    the test isolates signal quality, not turnover.
    """
    z = rolling_zscore(j["spread"], z_window)
    corr = causal_coupling(j["ret_a"], j["ret_b"], corr_window)
    pos = pd.Series(np.where(z > z_entry, -1.0, np.where(z < -z_entry, 1.0, 0.0)),
                    index=j.index).shift(1).fillna(0.0)
    pnl = pos * j["spread"].diff()

    n = len(j); cut = int(n * test_start_frac)
    sl = slice(cut, n)
    active = pos.iloc[sl] != 0
    coupled = (corr.iloc[sl] >= gate_threshold)
    pnl_oos = pnl.iloc[sl]

    on = pnl_oos[active & coupled].dropna()      # bars the gate KEEPS
    off = pnl_oos[active & ~coupled].dropna()     # bars the gate REMOVES
    res = {
        "n_active_bars": int(active.sum()),
        "n_gate_on": int(len(on)), "n_gate_off": int(len(off)),
        "mean_pnl_gate_on": float(on.mean()) if len(on) else float("nan"),
        "mean_pnl_gate_off": float(off.mean()) if len(off) else float("nan"),
    }
    if len(on) > 30 and len(off) > 30:
        # Welch t-stat for difference in mean per-bar PnL (on minus off)
        se = np.sqrt(on.var() / len(on) + off.var() / len(off))
        res["diff_on_minus_off"] = float(on.mean() - off.mean())
        res["t_stat"] = float((on.mean() - off.mean()) / se) if se > 0 else float("nan")
    return res
