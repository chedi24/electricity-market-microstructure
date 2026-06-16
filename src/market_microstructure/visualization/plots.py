"""Trade-layer figures. Each function returns the saved Path, or a str reason if
it skipped (missing data/columns). Scripts log the reason rather than crashing.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless / script-safe
import matplotlib.pyplot as plt
import pandas as pd

SkipOrPath = "Path | str"


def _save(fig, out_dir: Path, name: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


def daily_volume_by_symbol(summary: pd.DataFrame, out_dir: Path):
    if summary.empty:
        return "skipped daily_volume_by_symbol: no summary rows"
    mat = summary.pivot_table(index="date", columns="symbol", values="volume", aggfunc="sum").fillna(0)
    fig, ax = plt.subplots(figsize=(11, 5))
    mat.plot(ax=ax, marker="o", linewidth=1)
    ax.set_title("Daily traded volume by symbol")
    ax.set_ylabel("contracts")
    ax.legend(fontsize=7, ncol=2)
    return _save(fig, out_dir, "daily_volume_by_symbol.png")


def top_symbols_by_volume(summary: pd.DataFrame, out_dir: Path, top: int = 12):
    if summary.empty:
        return "skipped top_symbols_by_volume: no summary rows"
    tot = summary.groupby("symbol")["volume"].sum().sort_values(ascending=False).head(top)
    fig, ax = plt.subplots(figsize=(9, 5))
    tot.iloc[::-1].plot.barh(ax=ax)
    ax.set_title(f"Top {top} symbols by total volume")
    ax.set_xlabel("contracts")
    return _save(fig, out_dir, "top_symbols_by_volume.png")


def intraday_volume_curve(curve: pd.DataFrame, out_dir: Path, tz_label: str = "UTC"):
    if curve.empty:
        return "skipped intraday_volume_curve: empty curve"
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(curve["minute_of_day"] / 60.0, curve["volume"], width=0.2)
    ax.set_title(f"Intraday volume curve ({tz_label})")
    ax.set_xlabel("hour of day")
    ax.set_ylabel("total volume")
    return _save(fig, out_dir, "intraday_volume_curve.png")


def front_contract_price_volume(bars: pd.DataFrame, symbol: str | None, out_dir: Path):
    if bars.empty or symbol is None:
        return "skipped front_contract_price_volume: no bars or no front symbol"
    sub = bars[bars["symbol"] == symbol].sort_values("bar_start")
    if sub.empty:
        return f"skipped front_contract_price_volume: no bars for {symbol}"
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})
    ax1.plot(sub["bar_start"], sub["close"], linewidth=0.8)
    ax1.set_title(f"Front contract {symbol}: close & volume")
    ax1.set_ylabel("price")
    ax2.bar(sub["bar_start"], sub["volume"], width=0.0007)
    ax2.set_ylabel("volume")
    return _save(fig, out_dir, "front_contract_price_volume.png")


def aggressor_imbalance(flow: pd.DataFrame, symbol: str | None, out_dir: Path):
    if flow.empty:
        return "skipped aggressor_imbalance: no flow rows"
    sub = flow if symbol is None else flow[flow["symbol"] == symbol]
    if sub.empty:
        return f"skipped aggressor_imbalance: no flow for {symbol}"
    sub = sub.sort_values("date")
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.axhline(0, color="grey", linewidth=0.8)
    ax.plot(sub["date"], sub["imbalance"], marker="o")
    ax.set_ylim(-1, 1)
    ax.set_title(f"Aggressor imbalance{'' if symbol is None else ' — ' + symbol}")
    ax.set_ylabel("(buy-sell)/(buy+sell)")
    return _save(fig, out_dir, "aggressor_imbalance.png")


def roll_migration(summary: pd.DataFrame, out_dir: Path, symbols: list[str] | None = None):
    if summary.empty:
        return "skipped roll_migration: no summary rows"
    mat = summary.pivot_table(index="date", columns="symbol", values="volume", aggfunc="sum").fillna(0)
    if symbols:
        keep = [s for s in symbols if s in mat.columns]
        if not keep:
            return "skipped roll_migration: requested roll symbols not present"
        mat = mat[keep]
    else:
        mat = mat[mat.sum().sort_values(ascending=False).head(2).index]
    if mat.shape[1] < 2:
        return "skipped roll_migration: fewer than 2 symbols to compare"
    fig, ax = plt.subplots(figsize=(11, 4))
    mat.plot(ax=ax, marker="o")
    ax.set_title("Roll migration (volume share between leading contracts)")
    ax.set_ylabel("contracts")
    return _save(fig, out_dir, "roll_migration.png")
