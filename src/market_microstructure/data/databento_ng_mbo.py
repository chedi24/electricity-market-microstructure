"""Databento CME/NYMEX Natural Gas MBO adapter (Dataset B). Carries flags + sequence."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Iterator

import pandas as pd

from .databento_ng_trades import is_spread_symbol

STD_MBO_COLUMNS = [
    "ts_event", "ts_recv", "date", "symbol", "action", "side", "price",
    "size", "order_id", "flags", "sequence", "is_spread", "degraded",
]
_USECOLS = ["ts_event", "ts_recv", "action", "side", "price", "size",
            "order_id", "symbol", "flags", "sequence"]


def discover_mbo_files(raw_dir: Path, job_folder: str | None = None) -> list[Path]:
    search_roots: Iterable[Path]
    if job_folder:
        search_roots = [raw_dir / job_folder]
    else:
        search_roots = sorted(raw_dir.glob("GLBX-*"))
    files: list[Path] = []
    for root in search_roots:
        files.extend(sorted(root.glob("*.mbo.csv.zst")))
    return files


def iter_mbo_chunks(path: Path, chunksize: int = 1_000_000) -> Iterator[pd.DataFrame]:
    reader = pd.read_csv(
        path, compression="zstd", chunksize=chunksize,
        usecols=lambda c: c in _USECOLS,
        dtype={"action": "string", "side": "string", "symbol": "string"},
    )
    for chunk in reader:
        yield _standardize_chunk(chunk)


def _parse_ts(s: pd.Series) -> pd.Series:
    out = pd.to_datetime(s, utc=True, format="ISO8601", errors="coerce")
    if out.isna().all() and s.notna().any():
        out = pd.to_datetime(s, utc=True, errors="coerce")
    return out


def _standardize_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    out = chunk.copy()
    out["ts_event"] = _parse_ts(out["ts_event"])
    out["ts_recv"] = _parse_ts(out["ts_recv"]) if "ts_recv" in out.columns else pd.NaT
    out["date"] = out["ts_event"].dt.tz_convert("UTC").dt.date
    out["price"] = pd.to_numeric(out["price"], errors="coerce")
    out["size"] = pd.to_numeric(out["size"], errors="coerce")
    out["order_id"] = pd.to_numeric(out["order_id"], errors="coerce").astype("Int64")
    out["flags"] = pd.to_numeric(out.get("flags"), errors="coerce").fillna(0).astype("int64")
    out["sequence"] = pd.to_numeric(out.get("sequence"), errors="coerce").fillna(0).astype("int64")
    out["action"] = out["action"].astype("string").fillna("N")
    out["side"] = out["side"].astype("string").fillna("N")
    if "symbol" not in out.columns:
        out["symbol"] = pd.NA
    out["is_spread"] = is_spread_symbol(out["symbol"])
    return out


def convert_mbo_to_parquet(raw_dir: Path, out_dir: Path, degraded_dates: list[str],
                           job_folder: str | None = None, outrights_only: bool = True,
                           chunksize: int = 1_000_000) -> list[Path]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    files = discover_mbo_files(raw_dir, job_folder)
    if not files:
        return []
    degraded = {pd.Timestamp(d).date() for d in degraded_dates}
    out_dir.mkdir(parents=True, exist_ok=True)

    for f in files:
        print(f"  processing {f.name} ...", flush=True)
        writer_path = out_dir / f.name.replace(".mbo.csv.zst", ".mbo.parquet")
        writer = None
        for chunk in iter_mbo_chunks(f, chunksize=chunksize):
            chunk["degraded"] = chunk["date"].isin(degraded)
            if outrights_only:
                chunk = chunk[~chunk["is_spread"]]
            if chunk.empty:
                continue
            chunk = chunk[[c for c in STD_MBO_COLUMNS if c in chunk.columns]]
            table = pa.Table.from_pandas(chunk, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(writer_path, table.schema)
            writer.write_table(table)
        if writer is not None:
            writer.close()
    return files


def extract_trades_from_mbo(events: pd.DataFrame) -> pd.DataFrame:
    if events.empty:
        return events
    return events[events["action"] == "T"].reset_index(drop=True)
