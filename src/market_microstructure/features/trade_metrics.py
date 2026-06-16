"""Trade-based microstructure metrics from standardized trades.

Aggressor convention (Databento CME): side is the AGGRESSOR.
  B = aggressor lifted the ask  -> buy-initiated
  A = aggressor hit the bid     -> sell-initiated
  N = unknown / not classified
Aggressor imbalance = (buy_vol - sell_vol) / (buy_vol + sell_vol), in [-1, 1].
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def daily_symbol_summary(trades: pd.DataFrame) -> pd.DataFrame:
    """Per (date, symbol): trade count, volume, notional, VWAP, trade-size stats."""
    if trades.empty:
        return pd.DataFrame(
            columns=["date", "symbol", "n_trades", "volume", "notional",
                     "vwap", "avg_trade_size", "median_trade_size"]
        )
    df = trades.dropna(subset=["price", "size"]).copy()
    df["notional"] = df["price"] * df["size"]
    g = df.groupby(["date", "symbol"], observed=True)
    out = g.agg(
        n_trades=("price", "size"),
        volume=("size", "sum"),
        notional=("notional", "sum"),
        avg_trade_size=("size", "mean"),
        median_trade_size=("size", "median"),
    ).reset_index()
    out["vwap"] = out["notional"] / out["volume"].replace(0, np.nan)
    return out.sort_values(["date", "volume"], ascending=[True, False]).reset_index(drop=True)


def aggressor_flow_summary(trades: pd.DataFrame) -> pd.DataFrame:
    """Per (date, symbol): buy / sell / unknown volume and aggressor imbalance."""
    if trades.empty:
        return pd.DataFrame(
            columns=["date", "symbol", "buy_vol", "sell_vol", "unknown_vol", "imbalance"]
        )
    df = trades.dropna(subset=["size"]).copy()
    df["side"] = df["side"].astype("string").fillna("N")
    df["buy_vol"] = np.where(df["side"] == "B", df["size"], 0)
    df["sell_vol"] = np.where(df["side"] == "A", df["size"], 0)
    df["unknown_vol"] = np.where(~df["side"].isin(["A", "B"]), df["size"], 0)

    out = df.groupby(["date", "symbol"], observed=True).agg(
        buy_vol=("buy_vol", "sum"),
        sell_vol=("sell_vol", "sum"),
        unknown_vol=("unknown_vol", "sum"),
    ).reset_index()
    denom = (out["buy_vol"] + out["sell_vol"]).replace(0, np.nan)
    out["imbalance"] = (out["buy_vol"] - out["sell_vol"]) / denom
    return out.sort_values(["date", "symbol"]).reset_index(drop=True)


def most_liquid_symbol_by_date(summary: pd.DataFrame) -> pd.DataFrame:
    """Pick the highest-volume symbol per date from a daily_symbol_summary."""
    if summary.empty:
        return summary
    idx = summary.groupby("date")["volume"].idxmax()
    return summary.loc[idx, ["date", "symbol", "volume"]].reset_index(drop=True)


def intraday_volume_curve(trades: pd.DataFrame, tz: str = "UTC", bin_minutes: int = 15) -> pd.DataFrame:
    """Average traded volume by time-of-day bin (across all sessions)."""
    if trades.empty:
        return pd.DataFrame(columns=["minute_of_day", "volume"])
    df = trades.dropna(subset=["size"]).copy()
    local = df["ts_event"].dt.tz_convert(tz)
    minute = (local.dt.hour * 60 + local.dt.minute)
    df["bin"] = (minute // bin_minutes) * bin_minutes
    out = df.groupby("bin")["size"].sum().reset_index()
    out.columns = ["minute_of_day", "volume"]
    return out
