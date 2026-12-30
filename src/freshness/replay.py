"""Replay execution for quality evaluation and lean timed benchmarking paths."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib

import numpy as np

from freshness.config import BenchmarkConfig, ExperimentSpec
from freshness.data import PreparedDataset, WorkerBundle
from freshness.metrics import mrr_mind, ndcg_at_k
from freshness.protocol import build_schedule_boundaries, snapshot_boundary
from freshness.scorer import rank_candidates, score_candidates
from freshness.state import WorkloadStats, assert_count_invariants, create_state


@dataclass
class QualityOutcome:
    spec: ExperimentSpec
    total_dev_requests: int
    evaluated_requests: int
    zero_click_requests: int
    mean_ndcg10: float
    mean_mrr: float
    mean_snapshot_age_sec: float
    p95_snapshot_age_sec: float
    mean_effective_age_sec: float
    p95_effective_age_sec: float
    cold_start_candidate_rate: float
    all_cold_request_rate: float
    requests_with_ties_rate: float
    tied_candidate_rate: float
    ranking_sha256: str
    final_state_sha256: str
    dev_alignment_sha256: str
    workload: WorkloadStats
    # Per-request arrays kept in memory for paired user bootstrap (never written to disk)
    per_req_ndcg: np.ndarray
    per_req_mrr: np.ndarray
    valid_mask: np.ndarray


def _hash_state(n: np.ndarray, c: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(n.tobytes())
    h.update(c.tobytes())
    return h.hexdigest()


def run_quality_replay(
    dataset: PreparedDataset,
    spec: ExperimentSpec,
    cfg: BenchmarkConfig,
    *,
    check_invariants: bool = True,
) -> QualityOutcome:
    """Execute a full deterministic replay and compute ranking quality, staleness, and diagnostics."""
    stream = dataset.stream_for_spec(spec)
    state = create_state(spec.implementation, stream=stream, window_sec=cfg.window_sec)
    state.init(dataset.start_ts)
    if check_invariants:
        assert_count_invariants(state.n, state.c)

    boundaries = build_schedule_boundaries(
        start_ts=dataset.start_ts,
        end_ts=dataset.end_ts,
        dev_second_ts=dataset.dev_second_ts,
        period_sec=spec.period_sec,
    )
    b_idx = 0
    n_bounds = int(boundaries.size)

    n_dev = dataset.total_dev_requests
    per_req_ndcg = np.full(n_dev, np.nan, dtype=np.float64)
    per_req_mrr = np.full(n_dev, np.nan, dtype=np.float64)
    valid_mask = np.zeros(n_dev, dtype=bool)
    snapshot_ages = np.empty(n_dev, dtype=np.float64)

    total_cands = 0
    cold_cands = 0
    all_cold_reqs = 0
    reqs_with_ties = 0
    tied_cands = 0
    rank_hash = hashlib.sha256()

    dev_second_ts = dataset.dev_second_ts
    dev_sec_offsets = dataset.dev_second_req_offsets
    req_offsets = dataset.dev_req_offsets
    cand_items_all = dataset.dev_cand_items
    cand_labels_all = dataset.dev_cand_labels
    tie_keys_all = dataset.dev_tie_keys
    prior_alpha = cfg.prior_alpha
    prior_weight = cfg.prior_weight
    ndcg_k = cfg.ndcg_k

    for s_idx in range(dev_second_ts.size):
        t = int(dev_second_ts[s_idx])
        while b_idx < n_bounds and int(boundaries[b_idx]) <= t:
            state.advance(int(boundaries[b_idx]))
            if check_invariants:
                assert_count_invariants(state.n, state.c)
            b_idx += 1

        expected_b = snapshot_boundary(t, spec.period_sec)
        if state.boundary != expected_b:
            raise AssertionError(
                f"Boundary mismatch at t={t} for {spec.config_id}: state={state.boundary}, expected={expected_b}"
            )

        age_sec = float(t - state.boundary)
        r_start = int(dev_sec_offsets[s_idx])
        r_end = int(dev_sec_offsets[s_idx + 1])

        for r in range(r_start, r_end):
            snapshot_ages[r] = age_sec
            c0 = int(req_offsets[r])
            c1 = int(req_offsets[r + 1])
            cands = cand_items_all[c0:c1]
            ties = tie_keys_all[c0:c1]
            labels = cand_labels_all[c0:c1]

            scores = score_candidates(cands, state.n, state.c, prior_alpha, prior_weight)
            order = np.lexsort((ties, -scores))
            ranked_items = cands[order]
            rank_hash.update(ranked_items.tobytes())

            # Diagnostics: cold-start & ties
            k_len = int(cands.size)
            total_cands += k_len
            n_vals = state.n[cands]
            cold_here = int(np.sum(n_vals == 0))
            cold_cands += cold_here
            if cold_here == k_len:
                all_cold_reqs += 1

            if k_len > 1:
                sorted_scores = scores[order]
                eq_adj = sorted_scores[:-1] == sorted_scores[1:]
                if np.any(eq_adj):
                    reqs_with_ties += 1
                    tied_flags = np.zeros(k_len, dtype=bool)
                    tied_flags[:-1] |= eq_adj
                    tied_flags[1:] |= eq_adj
                    tied_cands += int(np.sum(tied_flags))

            if np.any(labels):
                ranked_labels = labels[order]
                per_req_ndcg[r] = ndcg_at_k(ranked_labels, k=ndcg_k)
                per_req_mrr[r] = mrr_mind(ranked_labels)
                valid_mask[r] = True

    if b_idx != n_bounds:
        raise AssertionError(f"Unprocessed boundaries remaining: {b_idx} != {n_bounds}")

    effective_ages = snapshot_ages + dataset.effective_delay_sec(spec)
    evaluated_requests = int(np.sum(valid_mask))
    zero_click_requests = n_dev - evaluated_requests

    return QualityOutcome(
        spec=spec,
        total_dev_requests=n_dev,
        evaluated_requests=evaluated_requests,
        zero_click_requests=zero_click_requests,
        mean_ndcg10=float(np.mean(per_req_ndcg[valid_mask])) if evaluated_requests > 0 else float("nan"),
        mean_mrr=float(np.mean(per_req_mrr[valid_mask])) if evaluated_requests > 0 else float("nan"),
        mean_snapshot_age_sec=float(np.mean(snapshot_ages)),
        p95_snapshot_age_sec=float(np.percentile(snapshot_ages, 95)),
        mean_effective_age_sec=float(np.mean(effective_ages)),
        p95_effective_age_sec=float(np.percentile(effective_ages, 95)),
        cold_start_candidate_rate=cold_cands / total_cands if total_cands > 0 else 0.0,
        all_cold_request_rate=all_cold_reqs / n_dev if n_dev > 0 else 0.0,
        requests_with_ties_rate=reqs_with_ties / n_dev if n_dev > 0 else 0.0,
        tied_candidate_rate=tied_cands / total_cands if total_cands > 0 else 0.0,
        ranking_sha256=rank_hash.hexdigest(),
        final_state_sha256=_hash_state(state.n, state.c),
        dev_alignment_sha256=dataset.dev_alignment_sha256,
        workload=state.stats,
        per_req_ndcg=per_req_ndcg,
        per_req_mrr=per_req_mrr,
        valid_mask=valid_mask,
    )


def run_timed_feature_maintenance(
    bundle: WorkerBundle,
    boundaries: np.ndarray,
    *,
    implementation: str,
    window_sec: int,
) -> WorkloadStats:
    """Timed path 1: initial table build + scheduled window maintenance only (no scoring)."""
    stream = bundle.to_feedback_stream()
    state = create_state(implementation, stream=stream, window_sec=window_sec)
    state.init(bundle.start_ts)
    for b in boundaries.tolist():
        state.advance(b)
    return state.stats


def run_timed_full_replay(
    bundle: WorkerBundle,
    boundaries: np.ndarray,
    *,
    implementation: str,
    window_sec: int,
    prior_alpha: float,
    prior_weight: float,
) -> tuple[WorkloadStats, int, int]:
    """Timed path 2: initial build + window maintenance + read-only candidate scoring & ranking."""
    stream = bundle.to_feedback_stream()
    state = create_state(implementation, stream=stream, window_sec=window_sec)
    state.init(bundle.start_ts)

    b_list = boundaries.tolist()
    b_idx = 0
    n_bounds = len(b_list)

    dev_second_ts = bundle.dev_second_ts.tolist()
    dev_sec_offsets = bundle.dev_second_req_offsets.tolist()
    req_offsets = bundle.dev_req_offsets.tolist()
    cand_items_all = bundle.dev_cand_items
    tie_keys_all = bundle.dev_tie_keys

    scored_rows = 0
    top1_checksum = 0

    for s_idx, t in enumerate(dev_second_ts):
        while b_idx < n_bounds and b_list[b_idx] <= t:
            state.advance(b_list[b_idx])
            b_idx += 1

        r_start = dev_sec_offsets[s_idx]
        r_end = dev_sec_offsets[s_idx + 1]
        n_arr = state.n
        c_arr = state.c
        for r in range(r_start, r_end):
            c0 = req_offsets[r]
            c1 = req_offsets[r + 1]
            cands = cand_items_all[c0:c1]
            ties = tie_keys_all[c0:c1]
            order = rank_candidates(cands, ties, n_arr, c_arr, prior_alpha, prior_weight)
            scored_rows += c1 - c0
            top1_checksum ^= int(cands[order[0]])

    return state.stats, scored_rows, top1_checksum
