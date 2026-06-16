"""Contract-roll detection from per-symbol daily volume.

Generic: works for any set of dated, symbol-keyed volume rows. For NG we expect
the front to migrate (e.g. NGM6 -> NGN6) around late May 2026; the same logic
applies to any rolling instrument.
"""

from __future__ import annotations

import pandas as pd


def daily_volume_matrix(summary: pd.DataFrame) -> pd.DataFrame:
    """Pivot a daily_symbol_summary into a date x symbol volume matrix."""
    if summary.empty:
        return pd.DataFrame()
    return (
        summary.pivot_table(index="date", columns="symbol", values="volume", aggfunc="sum")
        .fillna(0.0)
        .sort_index()
    )


def front_symbol_by_date(summary: pd.DataFrame) -> pd.Series:
    """Series date -> highest-volume symbol (the empirical 'front')."""
    if summary.empty:
        return pd.Series(dtype="object")
    idx = summary.groupby("date")["volume"].idxmax()
    s = summary.loc[idx].set_index("date")["symbol"]
    return s.sort_index()


def detect_roll(summary: pd.DataFrame) -> dict | None:
    """Detect the first date on which the front symbol changes.

    Returns {'roll_date', 'from_symbol', 'to_symbol'} or None if no change.
    """
    front = front_symbol_by_date(summary)
    changed = front.ne(front.shift())
    changed.iloc[0] = False if len(changed) else False
    roll_dates = front.index[changed]
    if len(roll_dates) == 0:
        return None
    rd = roll_dates[0]
    pos = list(front.index).index(rd)
    return {
        "roll_date": rd,
        "from_symbol": front.iloc[pos - 1],
        "to_symbol": front.iloc[pos],
    }
