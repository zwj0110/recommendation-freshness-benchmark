"""Ranking quality metrics (nDCG@10, MIND MRR) and user-clustered paired bootstrap."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_LOG2_DISCOUNTS_CACHE: dict[int, np.ndarray] = {}


def _discounts(length: int) -> np.ndarray:
    arr = _LOG2_DISCOUNTS_CACHE.get(length)
    if arr is None:
        arr = 1.0 / np.log2(np.arange(2, length + 2, dtype=np.float64))
        _LOG2_DISCOUNTS_CACHE[length] = arr
    return arr


def ndcg_at_k(ranked_labels: np.ndarray, k: int = 10) -> float:
    """Compute binary nDCG@k for a ranked list of 0/1 labels.

    Caller must exclude zero-click requests before averaging.
    """
    n_pos = int(np.sum(ranked_labels))
    if n_pos <= 0:
        return float("nan")
    cutoff = min(k, int(ranked_labels.size))
    top_labels = ranked_labels[:cutoff]
    disc = _discounts(cutoff)
    dcg = float(np.dot(top_labels, disc))
    ideal_pos = min(k, n_pos)
    idcg = float(np.sum(disc[:ideal_pos]))
    return dcg / idcg


def mrr_mind(ranked_labels: np.ndarray) -> float:
    """Compute MRR per official MIND evaluate.py: mean reciprocal rank across all clicked items."""
    n_pos = int(np.sum(ranked_labels))
    if n_pos <= 0:
        return float("nan")
    pos_ranks = np.flatnonzero(ranked_labels) + 1
    return float(np.sum(1.0 / pos_ranks) / n_pos)


@dataclass(frozen=True)
class BootstrapResult:
    delta: float
    ci_low: float
    ci_high: float
    crosses_zero: bool
    n_users: int
    n_requests: int


def paired_user_bootstrap(
    user_idx: np.ndarray,
    metric_candidate: np.ndarray,
    metric_baseline: np.ndarray,
    valid_mask: np.ndarray,
    n_replicates: int = 1000,
    seed: int = 42,
) -> BootstrapResult:
    """Paired user-clustered bootstrap for request-weighted mean difference (candidate - baseline).

    Draws users with replacement, retaining all evaluated requests of each sampled user,
    and recomputes the request-weighted mean difference on each replicate.
    """
    valid_users = user_idx[valid_mask]
    diffs = (metric_candidate[valid_mask] - metric_baseline[valid_mask]).astype(np.float64)
    n_requests = int(diffs.size)
    if n_requests == 0:
        raise ValueError("Cannot run bootstrap with zero evaluated requests.")

    point_delta = float(np.mean(diffs))

    # Map active users to dense 0..U-1 indices in deterministic order
    unique_users, inverse = np.unique(valid_users, return_inverse=True)
    n_users = int(unique_users.size)
    user_req_counts = np.bincount(inverse, minlength=n_users).astype(np.float64)
    user_diff_sums = np.bincount(inverse, weights=diffs, minlength=n_users).astype(np.float64)

    rng = np.random.default_rng(seed)
    boot_deltas = np.empty(n_replicates, dtype=np.float64)

    # Process in chunks to keep memory modest even for 50k+ users
    chunk_size = 100
    for start in range(0, n_replicates, chunk_size):
        end = min(start + chunk_size, n_replicates)
        b_cnt = end - start
        drawn = rng.integers(0, n_users, size=(b_cnt, n_users))
        num = np.sum(user_diff_sums[drawn], axis=1)
        den = np.sum(user_req_counts[drawn], axis=1)
        boot_deltas[start:end] = num / den

    ci_low, ci_high = np.percentile(boot_deltas, [2.5, 97.5])
    return BootstrapResult(
        delta=point_delta,
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        crosses_zero=bool(ci_low <= 0.0 <= ci_high),
        n_users=n_users,
        n_requests=n_requests,
    )
