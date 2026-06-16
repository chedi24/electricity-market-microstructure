"""OHLCV bar construction from standardized trades."""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_bars(trades: pd.DataFrame, freq: str = "1min") -> pd.DataFrame:
    """Aggregate standardized trades into per-symbol OHLCV+VWAP bars.

    Returns a long DataFrame indexed by (symbol, bar_start) with columns:
    open, high, low, close, volume, vwap, n_trades, log_return, realized_vol.

    realized_vol is the rolling std of intra-symbol log returns over a 30-bar
    window (NaN where insufficient history) — a simple bar-level vol proxy.
    """
    required = {"ts_event", "symbol", "price", "size"}
    missing = required - set(trades.columns)
    if missing:
        raise KeyError(f"build_bars missing columns: {sorted(missing)}")
    if trades.empty:
        return _empty_bars()

    df = trades.dropna(subset=["price", "size"]).copy()
    df["notional"] = df["price"] * df["size"]

    g = df.set_index("ts_event").groupby(
        ["symbol", pd.Grouper(freq=freq)]
    )
    bars = g.agg(
        open=("price", "first"),
        high=("price", "max"),
        low=("price", "min"),
        close=("price", "last"),
        volume=("size", "sum"),
        notional=("notional", "sum"),
        n_trades=("price", "size"),
    )
    bars = bars.dropna(subset=["open"]).reset_index()
    bars = bars.rename(columns={"ts_event": "bar_start"})
    bars["vwap"] = bars["notional"] / bars["volume"].replace(0, np.nan)

    bars = bars.sort_values(["symbol", "bar_start"])
    bars["log_return"] = (
        bars.groupby("symbol")["close"]
        .transform(lambda s: np.log(s).diff())
    )
    bars["realized_vol"] = (
        bars.groupby("symbol")["log_return"]
        .transform(lambda s: s.rolling(30, min_periods=5).std())
    )
    return bars.reset_index(drop=True)


def _empty_bars() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "symbol", "bar_start", "open", "high", "low", "close",
            "volume", "notional", "n_trades", "vwap", "log_return", "realized_vol",
        ]
    )
