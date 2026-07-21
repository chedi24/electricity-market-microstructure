"""Tests for manifest-versus-results reconciliation."""

import pandas as pd

from market_microstructure.analysis.reconciliation import reconcile


def test_exact_match_gives_empty_diffs():
    manifest = pd.DataFrame({"contract_id": [1, 2, 3]})
    results = pd.DataFrame({"contract_id": [1, 2, 3]})
    r = reconcile(manifest, results)
    assert r["n_manifest"] == r["n_results"] == 3
    assert not r["in_results_not_manifest"]
    assert not r["in_manifest_not_results"]
    assert not r["duplicated_in_results"]


def test_extra_result_not_in_manifest_detected():
    manifest = pd.DataFrame({"contract_id": [1, 2]})
    results = pd.DataFrame({"contract_id": [1, 2, 3]})
    r = reconcile(manifest, results)
    assert r["in_results_not_manifest"] == ["3"]
    assert not r["in_manifest_not_results"]


def test_missing_result_detected():
    manifest = pd.DataFrame({"contract_id": [1, 2, 3]})
    results = pd.DataFrame({"contract_id": [1, 2]})
    r = reconcile(manifest, results)
    assert r["in_manifest_not_results"] == ["3"]


def test_duplicate_in_results_detected_and_explains_count_mismatch():
    # exactly the reported 1190-vs-1191 shape: one id appears twice in results
    manifest = pd.DataFrame({"contract_id": [1, 2, 3]})
    results = pd.DataFrame({"contract_id": [1, 2, 3, 3]})
    r = reconcile(manifest, results)
    assert r["duplicated_in_results"] == ["3"]
    assert r["n_results"] == 3          # set-based count, not row count
    assert not r["in_results_not_manifest"]
    assert not r["in_manifest_not_results"]
