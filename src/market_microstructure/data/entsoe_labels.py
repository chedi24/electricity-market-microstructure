"""Ground-truth coupling labels for FR-DE from ENTSO-E Transparency data.

Definition (working, to be defended or replaced): the zones are DECOUPLED in a
given hour when the interconnector is saturated in some direction, i.e. when
physical cross-border flow is at (or within a tolerance of) the available
transfer capacity. Otherwise COUPLED. This is the capacity-based definition;
the price-based alternative (day-ahead price divergence) can disagree with it,
and comparing the two is itself thesis material.

Layered so the label logic is testable without network access:
  - compute_labels(flows, capacity, threshold): pure-pandas, unit-tested.
  - fetch_entsoe_inputs(...): thin wrapper over entsoe-py, needs an API token
    (free; email transparency@entsoe.eu, subject "RESTful API access").

Bidding-zone note: Germany is the DE_LU zone on ENTSO-E, not "DE".
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FR = "FR"
DE = "DE_LU"   # Germany-Luxembourg bidding zone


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
    return {
        "n_hours": int(len(d)),
        "frac_decoupled": round(float(dec.mean()), 4),
        "n_decoupling_episodes": episodes,
        "mean_utilization": round(float(labels["utilization"].mean()), 4),
    }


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
