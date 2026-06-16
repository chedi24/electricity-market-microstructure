"""Databento CME/NYMEX Natural Gas *trades* adapter (Dataset A)."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

STD_TRADE_COLUMNS = [
    "ts_event", "ts_recv", "date", "instrument_id",
    "symbol", "price", "size", "side", "is_spread", "degraded",
]

SPREAD_SEPARATORS = r"[-:]"


def is_spread_symbol(symbols: pd.Series) -> pd.Series:
    return symbols.astype("string").str.contains(SPREAD_SEPARATORS, regex=True, na=False)


def discover_trades_files(raw_dir: Path, job_folder: str | None = None) -> list[Path]:
    search_roots: Iterable[Path]
    if job_folder:
        search_roots = [raw_dir / job_folder]
    else:
        search_roots = sorted(raw_dir.glob("GLBX-*"))
    files: list[Path] = []
    for root in search_roots:
        files.extend(sorted(root.glob("*.trades.dbn.zst")))
    return files


def load_trades_file(path: Path) -> pd.DataFrame:
    import databento as db
    store = db.DBNStore.from_file(str(path))
    return store.to_df(price_type="decimal", map_symbols=True)


def standardize_trades(df: pd.DataFrame, degraded_dates: list[str]) -> pd.DataFrame:
    out = df.copy()
    if "ts_event" not in out.columns:
        out = out.reset_index()
    if "ts_event" not in out.columns:
        raise KeyError("Expected a 'ts_event' column or index in the trades frame.")
    out["ts_event"] = _to_utc(out["ts_event"])
    out["ts_recv"] = _to_utc(out["ts_recv"]) if "ts_recv" in out.columns else pd.NaT
    out["date"] = out["ts_event"].dt.tz_convert("UTC").dt.date
    if "symbol" not in out.columns:
        out["symbol"] = out.get("instrument_id", pd.Series(index=out.index)).astype(str)
    out["price"] = pd.to_numeric(out["price"], errors="coerce")
    out["size"] = pd.to_numeric(out["size"], errors="coerce").astype("Int64")
    out["side"] = (out.get("side", pd.Series("N", index=out.index))
                   .astype("string").fillna("N").astype("category"))
    out["is_spread"] = is_spread_symbol(out["symbol"])
    degraded = {pd.Timestamp(d).date() for d in degraded_dates}
    out["degraded"] = out["date"].isin(degraded)
    cols = [c for c in STD_TRADE_COLUMNS if c in out.columns]
    return out[cols].reset_index(drop=True)


def load_all_trades(raw_dir: Path, degraded_dates: list[str], job_folder: str | None = None,
                    drop_degraded: bool = False, outrights_only: bool = True) -> pd.DataFrame:
    files = discover_trades_files(raw_dir, job_folder)
    if not files:
        return pd.DataFrame(columns=STD_TRADE_COLUMNS)
    frames = [standardize_trades(load_trades_file(f), degraded_dates) for f in files]
    trades = pd.concat(frames, ignore_index=True).sort_values("ts_event").reset_index(drop=True)
    if outrights_only:
        trades = trades[~trades["is_spread"]].reset_index(drop=True)
    if drop_degraded:
        trades = trades[~trades["degraded"]].reset_index(drop=True)
    return trades


def _to_utc(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, utc=True, errors="coerce")
