"""Tests for nDCG@10, MIND MRR, and user-clustered paired bootstrap."""

from __future__ import annotations

import numpy as np
import pytest

from freshness.metrics import mrr_mind, ndcg_at_k, paired_user_bootstrap


def test_ndcg_and_mrr_basic_cases() -> None:
    assert ndcg_at_k(np.array([1, 0, 0], dtype=np.int8), k=10) == pytest.approx(1.0)
    assert mrr_mind(np.array([1, 0, 0], dtype=np.int8)) == pytest.approx(1.0)

    # Zero-click yields NaN (excluded by caller)
    assert np.isnan(ndcg_at_k(np.array([0, 0, 0], dtype=np.int8), k=10))
    assert np.isnan(mrr_mind(np.array([0, 0, 0], dtype=np.int8)))

    # Positive ranked at position 11 -> 0 for nDCG@10, 1/11 for MRR
    arr = np.zeros(12, dtype=np.int8)
    arr[10] = 1
    assert ndcg_at_k(arr, k=10) == pytest.approx(0.0)
    assert mrr_mind(arr) == pytest.approx(1.0 / 11.0)


def test_paired_user_bootstrap_request_weighted_and_deterministic() -> None:
    # User 0 has 3 requests (diff +0.1 each); User 1 has 1 request (diff +0.5); User 2 has 2 requests (diff +0.2)
    users = np.array([0, 0, 0, 1, 2, 2, 3], dtype=np.int32)
    base = np.array([0.4, 0.4, 0.4, 0.2, 0.5, 0.5, np.nan], dtype=np.float64)
    cand = np.array([0.5, 0.5, 0.5, 0.7, 0.7, 0.7, np.nan], dtype=np.float64)
    valid = np.array([True, True, True, True, True, True, False], dtype=bool)

    res1 = paired_user_bootstrap(users, cand, base, valid, n_replicates=1000, seed=42)
    res2 = paired_user_bootstrap(users, cand, base, valid, n_replicates=1000, seed=42)

    assert res1 == res2
    assert res1.n_users == 3
    assert res1.n_requests == 6
    expected_delta = (3 * 0.1 + 1 * 0.5 + 2 * 0.2) / 6.0
    assert res1.delta == pytest.approx(expected_delta, abs=1e-12)
    assert res1.ci_low >= 0.1 - 1e-12
    assert res1.ci_high <= 0.5 + 1e-12
    assert not res1.crosses_zero
