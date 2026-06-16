"""Tests for trade-based microstructure metrics."""

import numpy as np
import pandas as pd

from market_microstructure.features.trade_metrics import (
    aggressor_flow_summary,
    daily_symbol_summary,
    most_liquid_symbol_by_date,
)


def _trades():
    return pd.DataFrame(
        {
            "ts_event": pd.to_datetime(
                ["2026-05-14 00:00:00"] * 4 + ["2026-05-15 00:00:00"], utc=True
            ),
            "date": [pd.Timestamp("2026-05-14").date()] * 4
            + [pd.Timestamp("2026-05-15").date()],
            "symbol": ["NGM6", "NGM6", "NGN6", "NGM6", "NGN6"],
            "price": [3.0, 3.0, 4.0, 3.0, 4.0],
            "size": [10, 5, 7, 5, 2],
            "side": ["B", "A", "B", "N", "B"],
        }
    )


def test_daily_summary_volume_and_vwap():
    s = daily_symbol_summary(_trades())
    ngm6_d14 = s[(s["symbol"] == "NGM6") & (s["date"] == pd.Timestamp("2026-05-14").date())].iloc[0]
    assert ngm6_d14["volume"] == 20          # 10+5+5
    assert ngm6_d14["n_trades"] == 3
    assert np.isclose(ngm6_d14["vwap"], 3.0)


def test_aggressor_imbalance():
    f = aggressor_flow_summary(_trades())
    row = f[(f["symbol"] == "NGM6") & (f["date"] == pd.Timestamp("2026-05-14").date())].iloc[0]
    # buy=10 (B), sell=5 (A), unknown=5 (N) -> (10-5)/(10+5)=1/3
    assert row["buy_vol"] == 10
    assert row["sell_vol"] == 5
    assert row["unknown_vol"] == 5
    assert np.isclose(row["imbalance"], 1 / 3)


def test_most_liquid_symbol():
    s = daily_symbol_summary(_trades())
    liquid = most_liquid_symbol_by_date(s)
    d14 = liquid[liquid["date"] == pd.Timestamp("2026-05-14").date()].iloc[0]
    assert d14["symbol"] == "NGM6"  # 20 > 7


def test_empty_inputs():
    empty = pd.DataFrame(columns=["date", "symbol", "price", "size", "side", "ts_event"])
    assert daily_symbol_summary(empty).empty
    assert aggressor_flow_summary(empty).empty
