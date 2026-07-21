"""Manifest-versus-results reconciliation.

The paper flags: "the sample currently contains 1,191 report entries
although the intended manifest contained 1,190 products." This turns that
into a concrete, actionable diff instead of a bare count mismatch.
"""

from __future__ import annotations

import pandas as pd


def reconcile(manifest: pd.DataFrame, results: pd.DataFrame,
             id_col: str = "contract_id") -> dict:
    """Diff a manifest of intended contracts against a results table of
    contracts actually processed.

    Returns counts plus three concrete lists: ids present in results but not
    the manifest, ids in the manifest but missing from results, and any id
    duplicated within results (a likely source of an off-by-one count).
    """
    m_ids = manifest[id_col].astype(str)
    r_ids = results[id_col].astype(str)
    m_set, r_set = set(m_ids), set(r_ids)
    dup_mask = r_ids.duplicated(keep=False)
    return {
        "n_manifest": len(m_set),
        "n_results": len(r_set),
        "in_results_not_manifest": sorted(r_set - m_set),
        "in_manifest_not_results": sorted(m_set - r_set),
        "duplicated_in_results": sorted(r_ids[dup_mask].unique().tolist()),
    }
