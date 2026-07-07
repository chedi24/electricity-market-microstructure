"""Ground-truth coupling labels for FR-DE from ENTSO-E Transparency data.

PRIMARY definition (price-based): the zones are DECOUPLED in a given interval
when the day-ahead prices diverge, |P_FR - P_DE| > threshold (default 1 EUR/MWh);
otherwise COUPLED. Under market coupling, equal cleared prices mean the
interconnector is unconstrained; a price spread means congestion / the border
binds. This is the canonical, literature-standard definition and is the primary
label for FR-DE_LU because that border is FLOW-BASED coupled (Core FBMC): ENTSO-E
publishes NO bilateral day-ahead NTC for it, so the capacity-based label below
cannot be built there. (Confirmed empirically 2026-07-07:
query_net_transfer_capacity_dayahead(FR, DE_LU) -> NoMatchingDataError.)

SECONDARY / other borders (capacity-based): where a day-ahead NTC exists, the
zones are decoupled when physical flow saturates the available transfer capacity
in some direction. Kept for NTC-allocated borders and as a documented
alternative; it is NOT usable on the Core flow-based FR-DE_LU border.

Layered so the label logic is testable without network access:
  - compute_price_labels(p_fr, p_de, threshold): pure-pandas, unit-tested. PRIMARY.
  - compute_labels(flows, capacity, threshold): pure-pandas, unit-tested. NTC path.
  - fetch_entsoe_prices / fetch_entsoe_inputs: thin wrappers over entsoe-py, need
    an API token (free; email transparency@entsoe.eu, subject "RESTful API access").

Bidding-zone note: Germany is the DE_LU zone on ENTSO-E, not "DE".
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FR = "FR"
DE = "DE_LU"   # Germany-Luxembourg bidding zone


def compute_price_labels(price_fr: pd.Series, price_de: pd.Series,
                         threshold: float = 1.0) -> pd.DataFrame:
    """PRIMARY label: coupled/decoupled from day-ahead price divergence.

    Inputs are time-indexed day-ahead price Series (EUR/MWh) for FR and DE_LU,
    at whatever resolution ENTSO-E serves (currently 15-min). For each interval:
      spread     = price_fr - price_de
      decoupled  = |spread| > threshold        (default 1 EUR/MWh)
    A label is produced only where both prices are present, else NaN. The small
    threshold absorbs tick/rounding dust so exact-convergence intervals read as
    COUPLED rather than being flipped by sub-euro noise.
    """
    idx = price_fr.index.union(price_de.index)
    pf = price_fr.reindex(idx).astype(float)
    pd_ = price_de.reindex(idx).astype(float)
    spread = pf - pd_
    absspread = spread.abs()
    measurable = pf.notna() & pd_.notna()

    out = pd.DataFrame({
        "price_fr": pf, "price_de": pd_,
        "spread": spread, "abs_spread": absspread,
        "decoupled": pd.array(absspread > threshold, dtype="boolean"),
    })
    out.loc[~measurable, "decoupled"] = pd.NA
    out.index.name = "ts"
    return out


def compute_labels(flow_fr_de: pd.Series, flow_de_fr: pd.Series,
                   ntc_fr_de: pd.Series, ntc_de_fr: pd.Series,
                   threshold: float = 0.95) -> pd.DataFrame:
    """Hourly coupled/decoupled labels from flows and capacities.

    All inputs are time-indexed hourly Series (MW). For each hour:
      util_fr_de = flow_fr_de / ntc_fr_de   (and likewise de->fr)
      decoupled  = max(util_fr_de, util_de_fr) >= threshold
    Hours with missing or non-positive capacity in a direction are treated as
    unavailable in that direction (utilization NaN there); a label is produced
    if at least one direction is measurable, else NaN.
    """
    idx = flow_fr_de.index.union(flow_de_fr.index).union(
        ntc_fr_de.index).union(ntc_de_fr.index)
    f1 = flow_fr_de.reindex(idx).astype(float).clip(lower=0)
    f2 = flow_de_fr.reindex(idx).astype(float).clip(lower=0)
    c1 = ntc_fr_de.reindex(idx).astype(float)
    c2 = ntc_de_fr.reindex(idx).astype(float)

    u1 = f1 / c1.where(c1 > 0)
    u2 = f2 / c2.where(c2 > 0)
    util = pd.concat([u1, u2], axis=1).max(axis=1, skipna=True)

    out = pd.DataFrame({
        "util_fr_de": u1, "util_de_fr": u2, "utilization": util,
        "decoupled": pd.array(util >= threshold, dtype="boolean"),
    })
    out.loc[util.isna(), "decoupled"] = pd.NA
    out.index.name = "ts"
    return out


def label_summary(labels: pd.DataFrame) -> dict:
    d = labels["decoupled"].dropna()
    if d.empty:
        return {"n_hours": 0}
    dec = d.astype(bool)
    episodes = int(((~dec.shift(1, fill_value=False)) & dec).sum())
    out = {
        "n_hours": int(len(d)),
        "frac_decoupled": round(float(dec.mean()), 4),
        "n_decoupling_episodes": episodes,
    }
    # report the magnitude column that this label carries (price vs. NTC path)
    if "abs_spread" in labels:
        out["mean_abs_spread_eur"] = round(float(labels["abs_spread"].mean()), 4)
    elif "utilization" in labels:
        out["mean_utilization"] = round(float(labels["utilization"].mean()), 4)
    return out


def fetch_entsoe_prices(api_key: str, start: pd.Timestamp, end: pd.Timestamp):
    """Fetch FR and DE_LU day-ahead prices via entsoe-py (PRIMARY label input).

    Returns (price_fr, price_de) time-indexed Series in EUR/MWh, at the native
    ENTSO-E resolution (currently 15-min). Requires: pip install entsoe-py, and
    a Transparency API token.
    """
    from entsoe import EntsoePandasClient  # imported here: optional dependency
    client = EntsoePandasClient(api_key=api_key)
    price_fr = client.query_day_ahead_prices(FR, start=start, end=end)
    price_de = client.query_day_ahead_prices(DE, start=start, end=end)
    return price_fr, price_de


def fetch_entsoe_inputs(api_key: str, start: pd.Timestamp, end: pd.Timestamp):
    """Fetch FR<->DE_LU physical flows and day-ahead NTC via entsoe-py.

    Returns (flow_fr_de, flow_de_fr, ntc_fr_de, ntc_de_fr) hourly Series.
    Requires: pip install entsoe-py, and a Transparency API token.
    """
    from entsoe import EntsoePandasClient  # imported here: optional dependency
    client = EntsoePandasClient(api_key=api_key)
    flow_fr_de = client.query_crossborder_flows(FR, DE, start=start, end=end)
    flow_de_fr = client.query_crossborder_flows(DE, FR, start=start, end=end)
    ntc_fr_de = client.query_net_transfer_capacity_dayahead(FR, DE, start=start, end=end)
    ntc_de_fr = client.query_net_transfer_capacity_dayahead(DE, FR, start=start, end=end)
    return flow_fr_de, flow_de_fr, ntc_fr_de, ntc_de_fr
