"""Tests for quality-tier classification and crossed/one-sided cause diagnosis."""

import numpy as np
import pandas as pd

from market_microstructure.orderbook.quality import (
    cause_summary, classify_quality, diagnose_crossed_causes, quality_report,
    tier_counts,
)


def test_classify_quality_tiers_match_appendix_a():
    assert classify_quality(0.001, 0.0005, False, 5000) == "good"
    assert classify_quality(0.01, 0.003, False, 5000) == "usable"
    assert classify_quality(0.05, 0.01, False, 5000) == "rejected"


def test_classify_quality_large_gap_forces_rejected():
    assert classify_quality(0.001, 0.0005, True, 5000) == "rejected"


def test_classify_quality_too_few_rows_forces_rejected():
    assert classify_quality(0.0, 0.0, False, 100) == "rejected"


def test_classify_quality_nan_fraction_forces_rejected():
    assert classify_quality(float("nan"), 0.0, False, 5000) == "rejected"


def test_quality_report_derives_one_sided_fraction_and_gap_flag():
    v = pd.DataFrame({
        "contract_id": [1, 2, 3],
        "n_rows": [5000, 5000, 500],
        "crossed_fraction": [0.001, 0.618, 0.001],
        "n_one_sided": [2, 100, 1],
        "n_large_gaps": [0, 0, 0],
    })
    r = quality_report(v)
    assert list(r["quality_tier"]) == ["good", "rejected", "rejected"]
    counts = tier_counts(r)
    assert counts["good"] == 1 and counts["rejected"] == 2


def _seq(rows, t0="2026-06-17 13:00:00"):
    base = pd.Timestamp(t0, tz="UTC")
    recs = []
    for dt_s, action, side, price, size, oid, flags in rows:
        recs.append({"ts_event": base + pd.Timedelta(seconds=dt_s), "action": action,
                    "side": side, "price": price, "size": size, "order_id": oid,
                    "flags": flags})
    return pd.DataFrame(recs)


def test_orphan_cancel_causes_one_sided_state():
    # Both sides established first (rules out warmup), a legitimate cancel
    # removes the ask (one-sided, cause unclassified), then an orphan cancel
    # arrives while the book is still one-sided -> that row is 'orphan_activity'.
    ev = _seq([
        (0, "A", "B", 3.00, 5, 1, 0),
        (0, "A", "A", 3.02, 4, 2, 0),
        (1, "C", "A", 3.02, 4, 2, 0),      # legitimate cancel -> one-sided
        (2, "C", "B", 3.00, 5, 999, 0),    # orphan cancel, no effect on book
    ])
    diag = diagnose_crossed_causes(ev)
    assert (diag["kind"] == "one_sided").all()
    # 'warmup' is unavoidable at the very first event (only one side exists
    # yet); the meaningful check is that the later orphan is detected.
    assert set(diag["cause"]) <= {"unclassified", "orphan_activity", "warmup"}
    assert (diag["cause"] == "orphan_activity").any()


def test_post_gap_flagged_when_crossed_state_follows_long_silence():
    ev = _seq([
        (0, "A", "B", 3.00, 5, 1, 0),
        (0, "A", "A", 3.02, 4, 2, 0),
        (100, "A", "B", 3.05, 5, 3, 0),   # 100s gap, then a crossing add
    ])
    diag = diagnose_crossed_causes(ev, gap_threshold_s=5.0)
    crossed = diag[diag["kind"] == "crossed"]
    assert len(crossed) >= 1
    assert (crossed["cause"] == "post_gap").any()


def test_post_reset_flagged_within_window():
    ev = _seq([
        (0, "A", "B", 3.00, 5, 1, 0),
        (0, "A", "A", 3.02, 4, 2, 0),
        (1, "R", "N", float("nan"), 0, -1, 0),
        (1.5, "A", "B", 3.10, 5, 3, 0),   # one-sided right after reset
    ])
    diag = diagnose_crossed_causes(ev, reset_window_s=2.0)
    assert (diag["cause"] == "post_reset").any()


def test_opening_snapshot_flag_detected():
    F_SNAPSHOT = 8
    ev = _seq([
        (0, "A", "B", 3.00, 5, 1, F_SNAPSHOT),   # in snapshot -> one-sided, tagged
    ])
    diag = diagnose_crossed_causes(ev)
    assert (diag["cause"] == "opening_snapshot").all()


def test_cause_summary_shares_sum_to_one_per_kind():
    diag = pd.DataFrame({
        "ts": pd.to_datetime(["2026-01-01"] * 4, utc=True),
        "kind": ["crossed", "crossed", "one_sided", "one_sided"],
        "cause": ["post_gap", "post_gap", "orphan_activity", "unclassified"],
    })
    s = cause_summary(diag)
    for kind, grp in s.groupby("kind"):
        assert np.isclose(grp["share"].sum(), 1.0)


def test_opening_warmup_tagged_not_unclassified():
    # first event is always one-sided (book starts empty): benign warm-up,
    # not an anomaly, so it must be tagged 'warmup' rather than 'unclassified'.
    ev = _seq([
        (0, "A", "B", 3.00, 5, 1, 0),   # one-sided: no ask yet -> warmup
        (0, "A", "A", 3.02, 4, 2, 0),   # now two-sided, no further flags
    ])
    diag = diagnose_crossed_causes(ev)
    assert len(diag) == 1
    assert diag.iloc[0]["cause"] == "warmup"


def test_steady_state_two_sided_book_returns_no_further_flags():
    ev = _seq([
        (0, "A", "B", 3.00, 5, 1, 0),
        (0, "A", "A", 3.02, 4, 2, 0),
        (1, "A", "B", 2.99, 3, 3, 0),   # both sides already present: clean
    ])
    diag = diagnose_crossed_causes(ev)
    assert len(diag) == 1        # only the initial warm-up moment
    assert diag.iloc[0]["cause"] == "warmup"
