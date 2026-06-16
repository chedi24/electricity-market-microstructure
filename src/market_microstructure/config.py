"""Configuration loading and path resolution.

All paths in config.yaml are relative to the repository root. The repo root is
located by walking up from this file until a directory containing config/config.yaml
is found, so scripts work regardless of the current working directory.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


def find_repo_root(start: Path | None = None) -> Path:
    """Walk upward until we find config/config.yaml."""
    here = (start or Path(__file__)).resolve()
    for parent in [here, *here.parents]:
        if (parent / "config" / "config.yaml").is_file():
            return parent
    raise FileNotFoundError(
        "Could not locate config/config.yaml above this file. "
        "Run from inside the repository."
    )


@dataclass
class Config:
    raw_dir: Path
    interim_dir: Path
    processed_dir: Path
    figures_dir: Path
    tables_dir: Path
    degraded_dates: list[str]
    tz_utc: str
    tz_exchange: str
    contract_size: float
    tick_size: float
    bar_freq: str
    focus_symbols: list[str] | None
    trades_folder: str | None
    mbo_folder: str | None
    root: Path
    raw: dict[str, Any] = field(default_factory=dict)

    def ensure_dirs(self) -> None:
        for d in (self.interim_dir, self.processed_dir, self.figures_dir, self.tables_dir):
            d.mkdir(parents=True, exist_ok=True)


def load_config(path: str | Path | None = None) -> Config:
    root = find_repo_root()
    cfg_path = Path(path) if path else root / "config" / "config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    p = raw["paths"]
    jobs = raw.get("jobs", {}) or {}
    instr = raw.get("instrument", {}) or {}

    return Config(
        raw_dir=root / p["raw"],
        interim_dir=root / p["interim"],
        processed_dir=root / p["processed"],
        figures_dir=root / p["figures"],
        tables_dir=root / p["tables"],
        degraded_dates=list(raw.get("degraded_dates", []) or []),
        tz_utc=raw.get("tz_utc", "UTC"),
        tz_exchange=raw.get("tz_exchange", "America/New_York"),
        contract_size=float(instr.get("contract_size", 1)),
        tick_size=float(instr.get("tick_size", 0.0)),
        bar_freq=raw.get("bars", {}).get("freq", "1min"),
        focus_symbols=raw.get("focus_symbols"),
        trades_folder=jobs.get("trades_folder"),
        mbo_folder=jobs.get("mbo_folder"),
        root=root,
        raw=raw,
    )
