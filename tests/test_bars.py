"""Tests for OHLCV bar construction."""

import numpy as np
import pandas as pd

from market_microstructure.features.bars import build_bars


def _trades():
    ts = pd.to_datetime(
        [
            "2026-05-14 00:00:05", "2026-05-14 00:00:40", "2026-05-14 00:00:55",
            "2026-05-14 00:01:10", "2026-05-14 00:01:30",
        ],
        utc=True,
    )
    return pd.DataFrame(
        {
            "ts_event": ts,
            "symbol": ["NGM6"] * 5,
            "price": [3.000, 3.010, 2.990, 3.020, 3.030],
            "size": [2, 3, 5, 1, 4],
        }
    )


def test_ohlcv_values():
    bars = build_bars(_trades(), freq="1min")
    assert len(bars) == 2
    b0 = bars.iloc[0]
    assert b0["open"] == 3.000
    assert b0["high"] == 3.010
    assert b0["low"] == 2.990
    assert b0["close"] == 2.990
    assert b0["volume"] == 10           # 2+3+5
    assert b0["n_trades"] == 3


def test_vwap():
    bars = build_bars(_trades(), freq="1min")
    b0 = bars.iloc[0]
    expected = (3.000 * 2 + 3.010 * 3 + 2.990 * 5) / 10
    assert np.isclose(b0["vwap"], expected)


def test_log_return_first_bar_nan():
    bars = build_bars(_trades(), freq="1min").sort_values("bar_start")
    assert np.isnan(bars.iloc[0]["log_return"])
    assert np.isclose(bars.iloc[1]["log_return"], np.log(3.030 / 2.990))


def test_empty_input():
    bars = build_bars(pd.DataFrame(columns=["ts_event", "symbol", "price", "size"]))
    assert bars.empty
