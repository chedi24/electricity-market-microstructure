"""Reconstruction-quality classification and crossed/one-sided cause diagnosis.

The paper's own finding: a zero-tolerance validity rule (any crossed or
one-sided snapshot) rejects every contract, while the median contract is
crossed only ~0.10% of the time and a distinct tail is crossed for most of
its life. Appendix A's illustrative tiers replace that binary flag with a
graded concept; `classify_quality` implements exactly those thresholds.

`diagnose_crossed_causes` goes one step further: for each crossed or
one-sided snapshot in a single-contract event stream, it tags a probable
cause so "why is this contract bad" is a distribution over causes rather
than an unexplained fraction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .reconstruction import BOOK_ACTIONS, F_SNAPSHOT, OrderBookReconstructor

# Appendix A thresholds, verbatim.
_TIERS = {
    "good": {"crossed_fraction": 0.005, "one_sided_fraction": 0.001},
    "usable": {"crossed_fraction": 0.02, "one_sided_fraction": 0.005},
}
_MIN_ROWS = 1_000


def classify_quality(crossed_fraction: float, one_sided_fraction: float,
                     has_large_gap: bool, n_rows: int) -> str:
    """One of 'good' / 'usable' / 'rejected', per Appendix A.

    Good:    crossed < 0.5%, one-sided < 0.1%, no large gaps, >= 1000 rows.
    Usable:  crossed < 2%,   one-sided < 0.5%, no large gaps, >= 1000 rows.
    Rejected: everything else.
    NaN crossed/one-sided fractions (e.g. n_rows == 0) are rejected.
    """
    if (n_rows < _MIN_ROWS or has_large_gap
            or not np.isfinite(crossed_fraction) or not np.isfinite(one_sided_fraction)):
        return "rejected"
    if (crossed_fraction < _TIERS["good"]["crossed_fraction"]
            and one_sided_fraction < _TIERS["good"]["one_sided_fraction"]):
        return "good"
    if (crossed_fraction < _TIERS["usable"]["crossed_fraction"]
            and one_sided_fraction < _TIERS["usable"]["one_sided_fraction"]):
        return "usable"
    return "rejected"


def quality_report(validation: pd.DataFrame) -> pd.DataFrame:
    """Attach a quality_tier column to a per-contract validation table.

    Expects columns: crossed_fraction, one_sided_fraction (or n_one_sided +
    n_rows, from which the fraction is derived), n_large_gaps (or
    has_large_gap), n_rows.
    """
    v = validation.copy()
    if "one_sided_fraction" not in v.columns:
        v["one_sided_fraction"] = v["n_one_sided"] / v["n_rows"].replace(0, np.nan)
    if "has_large_gap" not in v.columns:
        v["has_large_gap"] = v["n_large_gaps"].fillna(0) > 0
    v["quality_tier"] = [
        classify_quality(row.crossed_fraction, row.one_sided_fraction,
                         bool(row.has_large_gap), int(row.n_rows))
        for row in v.itertuples()
    ]
    return v


def tier_counts(validation_with_tier: pd.DataFrame) -> pd.Series:
    return validation_with_tier["quality_tier"].value_counts().reindex(
        ["good", "usable", "rejected"], fill_value=0)


# --- crossed / one-sided cause diagnosis ------------------------------------

@dataclass
class _DiagState:
    last_ts: pd.Timestamp | None = None
    last_reset_ts: pd.Timestamp | None = None
    orphan_cancels_before: int = 0
    orphan_modifies_before: int = 0


def diagnose_crossed_causes(events: pd.DataFrame, gap_threshold_s: float = 5.0,
                            reset_window_s: float = 2.0) -> pd.DataFrame:
    """Tag each crossed or one-sided snapshot in a single-contract event
    stream with a probable cause.

    Replays the event stream once with `OrderBookReconstructor`, checking
    book state after every applied book action (A/C/M/R). For each
    crossed (best_bid >= best_ask) or one-sided (missing either quote)
    snapshot, assigns one cause by priority:

      1. 'opening_snapshot'   - event carries the Databento-style snapshot
                                flag (F_SNAPSHOT bit), i.e. book still being
                                built from an opening replay, not steady state.
      2. 'warmup'             - one-sided because the opposite side has never
                                once been populated since the contract opened
                                (the book always starts one-sided; benign).
      3. 'post_reset'         - occurs within `reset_window_s` of an R action.
      4. 'post_gap'           - preceded by an inter-event gap > gap_threshold_s
                                (missed messages / feed discontinuity).
      5. 'orphan_activity'    - an orphan cancel or orphan modify was recorded
                                since the last checked state (stale resting
                                order the reconstructor never saw added).
      6. 'unclassified'       - none of the above; needs manual inspection.

    Required columns: ts_event, action, side, price, size, order_id.
    Optional: sequence (tiebreak), flags (snapshot suppression bit).
    """
    required = {"ts_event", "action", "side", "price", "size", "order_id"}
    missing = required - set(events.columns)
    if missing:
        raise KeyError(f"diagnose_crossed_causes missing columns: {sorted(missing)}")
    if events.empty:
        return pd.DataFrame(columns=["ts", "kind", "cause"])

    sort_keys = ["ts_event", "sequence"] if "sequence" in events.columns else ["ts_event"]
    ev = events.dropna(subset=["ts_event"]).sort_values(sort_keys).reset_index(drop=True)
    flags = ev["flags"].to_numpy() if "flags" in ev.columns else np.zeros(len(ev), dtype=int)

    recon = OrderBookReconstructor()
    state = _DiagState()
    ever_had_bid, ever_had_ask = False, False
    rows: list[dict] = []
    gap_thr = pd.Timedelta(seconds=gap_threshold_s)
    reset_win = pd.Timedelta(seconds=reset_window_s)

    for i, (ts, action, side, price, size, oid) in enumerate(zip(
        ev["ts_event"], ev["action"], ev["side"], ev["price"], ev["size"], ev["order_id"],
    )):
        action_s = str(action)
        gap = None if state.last_ts is None else ts - state.last_ts
        pre_orphan_c, pre_orphan_m = recon.stats.orphan_cancels, recon.stats.orphan_modifies

        if action_s in BOOK_ACTIONS:
            recon.apply(action_s, str(side),
                       float(price) if pd.notna(price) else float("nan"),
                       float(size) if pd.notna(size) else 0.0,
                       int(oid) if pd.notna(oid) else -1)
        if action_s == "R":
            state.last_reset_ts = ts

        b, a = recon.book.best_bid(), recon.book.best_ask()
        crossed = b is not None and a is not None and b >= a
        one_sided = (b is None) != (a is None)
        ever_had_bid = ever_had_bid or bool(recon.book.bids)
        ever_had_ask = ever_had_ask or bool(recon.book.asks)

        if crossed or one_sided:
            in_snapshot = bool(int(flags[i]) & F_SNAPSHOT) if flags is not None else False
            is_warmup = one_sided and ((b is None and not ever_had_bid)
                                       or (a is None and not ever_had_ask))
            near_reset = (state.last_reset_ts is not None and (ts - state.last_reset_ts) <= reset_win)
            post_gap = gap is not None and gap > gap_thr
            new_orphans = (recon.stats.orphan_cancels > pre_orphan_c
                          or recon.stats.orphan_modifies > pre_orphan_m)

            if in_snapshot:
                cause = "opening_snapshot"
            elif is_warmup:
                cause = "warmup"
            elif near_reset:
                cause = "post_reset"
            elif post_gap:
                cause = "post_gap"
            elif new_orphans:
                cause = "orphan_activity"
            else:
                cause = "unclassified"

            rows.append({"ts": ts, "kind": "crossed" if crossed else "one_sided", "cause": cause})

        state.last_ts = ts

    return pd.DataFrame(rows)


def cause_summary(diagnosis: pd.DataFrame) -> pd.DataFrame:
    """Counts and share of each cause, split by crossed vs one-sided."""
    if diagnosis.empty:
        return pd.DataFrame(columns=["kind", "cause", "n", "share"])
    out = (diagnosis.groupby(["kind", "cause"]).size().rename("n").reset_index())
    out["share"] = out["n"] / out.groupby("kind")["n"].transform("sum")
    return out.sort_values(["kind", "n"], ascending=[True, False]).reset_index(drop=True)
