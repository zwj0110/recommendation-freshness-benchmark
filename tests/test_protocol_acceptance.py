"""Section 5 acceptance tests: hand-calculated example, time-leakage, boundaries, and edge cases."""

from __future__ import annotations

import numpy as np
import pytest

from freshness.config import BenchmarkConfig, ExperimentSpec
from freshness.data import (
    ImpressionRecord,
    parse_mind_timestamp,
    prepare_dataset_from_records,
)
from freshness.metrics import mrr_mind, ndcg_at_k
from freshness.protocol import build_periodic_boundaries, snapshot_boundary
from freshness.replay import run_quality_replay
from freshness.scorer import rank_candidates, score_candidates
from freshness.state import FullRecomputeState, IncrementalState
from freshness.synthetic import build_acceptance_example_records


def _prep(records: list[ImpressionRecord], *, train: list[ImpressionRecord] | None = None, delays=(0, 300), window_sec=86400, seed=42):
    return prepare_dataset_from_records(
        train_records=train or [],
        dev_records=records,
        train_anomalies={},
        dev_anomalies={},
        dataset_mode="SYNTHETIC",
        input_sources={"mode": "UNIT_TEST"},
        delays_sec=delays,
        window_sec=window_sec,
        seed=seed,
    )


@pytest.mark.parametrize("impl", ["incremental", "full"])
def test_section5_hand_calculated_acceptance_example(impl: str) -> None:
    """Exact verification of the 5-row acceptance table in Section 5."""
    records = build_acceptance_example_records()
    dataset = _prep(records, delays=(300,), window_sec=86400, seed=42)
    cfg = BenchmarkConfig(feedback_delay_sec=300, window_sec=86400, prior_mean=0.05, prior_weight=20.0, seed=42)

    # Check 60min at request #5 (10:17:00, boundary b = 10:00:00)
    spec_60 = ExperimentSpec("60min", "60min", 3600, impl, 300, True, "main_incremental")
    out_60 = run_quality_replay(dataset, spec_60, cfg)
    assert out_60.per_req_ndcg[4] == pytest.approx(0.630930, abs=1e-6)
    assert out_60.per_req_mrr[4] == pytest.approx(0.5, abs=1e-12)

    # Verify exact item counts & scores at b = 10:00:00
    st60 = IncrementalState(dataset.feedback_streams[300], window_sec=86400) if impl == "incremental" else FullRecomputeState(dataset.feedback_streams[300], window_sec=86400)
    st60.init(dataset.start_ts)
    for b in build_periodic_boundaries(dataset.start_ts, dataset.end_ts, 3600):
        st60.advance(int(b))
    # Items sorted alphabetically: 0='A', 1='B'
    scores_60 = score_candidates(np.array([0, 1], dtype=np.int32), st60.n, st60.c, 1.0, 20.0)
    assert scores_60[0] == pytest.approx(2.0 / 21.0, abs=1e-12)
    assert scores_60[1] == pytest.approx(1.0 / 21.0, abs=1e-12)

    # Check 10min at request #5 (10:17:00, boundary b = 10:10:00)
    spec_10 = ExperimentSpec("10min", "10min", 600, impl, 300, True, "main_incremental")
    out_10 = run_quality_replay(dataset, spec_10, cfg)
    assert out_10.per_req_ndcg[4] == pytest.approx(1.0, abs=1e-12)
    assert out_10.per_req_mrr[4] == pytest.approx(1.0, abs=1e-12)

    st10 = IncrementalState(dataset.feedback_streams[300], window_sec=86400) if impl == "incremental" else FullRecomputeState(dataset.feedback_streams[300], window_sec=86400)
    st10.init(dataset.start_ts)
    for b in build_periodic_boundaries(dataset.start_ts, dataset.end_ts, 600):
        st10.advance(int(b))
    scores_10 = score_candidates(np.array([0, 1], dtype=np.int32), st10.n, st10.c, 1.0, 20.0)
    assert scores_10[0] == pytest.approx(2.0 / 23.0, abs=1e-12)
    assert scores_10[1] == pytest.approx(3.0 / 23.0, abs=1e-12)


def test_no_label_or_future_time_leakage_and_same_second_invariance() -> None:
    """Flipping current click, mutating future rows, or shuffling same-second rows must not leak."""
    base_records = build_acceptance_example_records()
    cfg = BenchmarkConfig(feedback_delay_sec=300, window_sec=86400, seed=42)

    # 1. Flip current request #5 click from B -> A: ranking must remain bit-identical!
    flipped = list(base_records)
    last = flipped[-1]
    flipped[-1] = ImpressionRecord(
        split=last.split,
        impression_id=last.impression_id,
        user_id=last.user_id,
        ts=last.ts,
        cand_news_ids=last.cand_news_ids,
        cand_labels=(1, 0),
    )
    ds_orig = _prep(base_records, delays=(0, 300))
    ds_flip = _prep(flipped, delays=(0, 300))

    for cadence, period, delay in (("60min", 3600, 300), ("10min", 600, 300), ("event_driven", None, 0)):
        spec = ExperimentSpec(cadence, cadence, period, "incremental", delay, True, "main_incremental")
        o1 = run_quality_replay(ds_orig, spec, cfg)
        o2 = run_quality_replay(ds_flip, spec, cfg)
        assert o1.ranking_sha256 == o2.ranking_sha256

    # 2. Mutating future records must not alter past predictions
    extra_future_a = base_records + [
        ImpressionRecord("dev", "6", "U6", parse_mind_timestamp("11/15/2019 10:30:00 AM"), ("A", "B"), (1, 0)),
    ]
    extra_future_b = base_records + [
        ImpressionRecord("dev", "6", "U6", parse_mind_timestamp("11/15/2019 10:30:00 AM"), ("A", "B"), (0, 1)),
    ]
    ds_fa = _prep(extra_future_a, delays=(0, 300))
    ds_fb = _prep(extra_future_b, delays=(0, 300))
    spec_ev = ExperimentSpec("ev", "event_driven", None, "incremental", 0, True, "main_incremental")
    oa = run_quality_replay(ds_fa, spec_ev, cfg)
    ob = run_quality_replay(ds_fb, spec_ev, cfg)
    np.testing.assert_allclose(oa.per_req_ndcg[:5], ob.per_req_ndcg[:5])
    np.testing.assert_allclose(oa.per_req_mrr[:5], ob.per_req_mrr[:5])

    # 3. Same-second requests under D=0 must be mutually invisible & order-invariant
    t_same = parse_mind_timestamp("11/15/2019 10:00:00 AM")
    r1 = ImpressionRecord("dev", "10", "U10", t_same, ("A", "B"), (1, 0))
    r2 = ImpressionRecord("dev", "11", "U11", t_same, ("A", "B"), (0, 1))
    ds_s1 = _prep([r1, r2], delays=(0,))
    ds_s2 = _prep([r2, r1], delays=(0,))
    out_s1 = run_quality_replay(ds_s1, spec_ev, cfg)
    out_s2 = run_quality_replay(ds_s2, spec_ev, cfg)
    assert out_s1.ranking_sha256 == out_s2.ranking_sha256
    # Both requests saw empty state (cold-start rate == 1.0) despite D=0
    assert out_s1.cold_start_candidate_rate == pytest.approx(1.0)


def test_window_lower_bound_exact_cross_day_empty_intervals_and_trailing_train() -> None:
    """Verify exact [b - W, b) inclusion, cross-day gaps, empty periods, and trailing train feedback."""
    # Day 1 train:
    # - 11/14 00:00:00 with D=300 -> avail 00:05:00
    # - 11/14 23:57:00 with D=300 -> avail 11/15 00:02:00 (trailing train arriving during dev!)
    # - 11/14 00:04:59 with D=300 -> avail 00:09:59 (expires at 11/15 00:10:00!)
    # - 11/14 00:05:00 with D=300 -> avail 00:10:00 (exact lower bound at 11/15 00:10:00 -> INCLUDED!)
    train = [
        ImpressionRecord("train", "t1", "UT1", parse_mind_timestamp("11/14/2019 12:04:59 AM"), ("OLD", "KEEP"), (1, 0)),
        ImpressionRecord("train", "t2", "UT2", parse_mind_timestamp("11/14/2019 12:05:00 AM"), ("KEEP", "TRAIL"), (1, 0)),
        ImpressionRecord("train", "t3", "UT3", parse_mind_timestamp("11/14/2019 11:57:00 PM"), ("TRAIL", "OLD"), (1, 0)),
    ]
    # Dev spans across two days with an empty gap from 00:15 Day15 to 01:05 Day16
    dev = [
        ImpressionRecord("dev", "d1", "UD1", parse_mind_timestamp("11/15/2019 12:05:00 AM"), ("OLD", "KEEP", "TRAIL"), (0, 1, 0)),
        ImpressionRecord("dev", "d2", "UD2", parse_mind_timestamp("11/15/2019 12:10:30 AM"), ("OLD", "KEEP", "TRAIL"), (0, 0, 1)),
        ImpressionRecord("dev", "d3", "UD3", parse_mind_timestamp("11/16/2019 01:05:00 AM"), ("OLD", "KEEP", "TRAIL"), (1, 0, 0)),
    ]
    ds = _prep(dev, train=train, delays=(300,), window_sec=86400)
    stream = ds.feedback_streams[300]

    # Sorted items: 0='KEEP', 1='OLD', 2='TRAIL'
    inc = IncrementalState(stream, window_sec=86400)
    full = FullRecomputeState(stream, window_sec=86400)
    inc.init(ds.start_ts)  # 11/15 00:00:00
    full.init(ds.start_ts)

    # At 11/15 00:00:00: t1 (avail 11/14 00:09:59) and t2 (avail 11/14 00:10:00) are IN;
    # trailing t3 (avail 11/15 00:02:00) is NOT yet in!
    np.testing.assert_array_equal(inc.n, full.n)
    np.testing.assert_array_equal(inc.c, full.c)
    assert inc.n[2] == 1 and inc.c[2] == 0  # TRAIL appeared in t2 only, NOT t3 yet
    assert inc.n[1] == 1 and inc.c[1] == 1  # OLD clicked in t1

    # Advance to 11/15 00:10:00 (10min boundary):
    # Window is [11/14 00:10:00, 11/15 00:10:00)
    # - t1 (avail 11/14 00:09:59) is 1 second BEFORE lower bound -> EXPIRED!
    # - t2 (avail 11/14 00:10:00) is EXACT lower bound -> INCLUDED!
    # - t3 (avail 11/15 00:02:00) arrived -> INCLUDED!
    # - d1 (s=00:05:00 -> avail 00:10:00) is EXACT upper bound -> EXCLUDED!
    b_0010 = parse_mind_timestamp("11/15/2019 12:10:00 AM")
    inc.advance(b_0010)
    full.advance(b_0010)
    np.testing.assert_array_equal(inc.n, full.n)
    np.testing.assert_array_equal(inc.c, full.c)
    # Active events are strictly t2 + t3:
    # KEEP: n=1, c=1 (from t2); OLD: n=1, c=0 (from t3; t1 expired!); TRAIL: n=2, c=1 (t2 + t3)
    assert (inc.n[0], inc.c[0]) == (1, 1)
    assert (inc.n[1], inc.c[1]) == (1, 0)
    assert (inc.n[2], inc.c[2]) == (2, 1)

    # Periodic 60min boundaries across empty intervals + cross-day to 11/16 01:05:00
    bounds = build_periodic_boundaries(ds.start_ts, ds.end_ts, 3600)
    # From 11/15 01:00 to 11/16 01:00 inclusive = 25 hourly boundaries
    assert bounds.size == 25
    assert bounds[-1] == snapshot_boundary(ds.end_ts, 3600)


def test_edge_cases_cold_start_ties_zero_click_multi_click_and_short_lists() -> None:
    """Verify cold-start score, deterministic ties, zero-click handling, multi-click MRR, and <10 cands."""
    # Multi-click hand-calculated MRR: positives at rank 1 and rank 3 => (1 + 1/3) / 2 = 2/3
    labels = np.array([1, 0, 1, 0, 0], dtype=np.int8)
    assert mrr_mind(labels) == pytest.approx((1.0 + 1.0 / 3.0) / 2.0, abs=1e-12)
    # Also verify <10 candidates nDCG@10 exact value
    expected_dcg = 1.0 / np.log2(2) + 1.0 / np.log2(4)
    expected_idcg = 1.0 / np.log2(2) + 1.0 / np.log2(3)
    assert ndcg_at_k(labels, k=10) == pytest.approx(expected_dcg / expected_idcg, abs=1e-12)

    # Replay with zero-click request, multi-click request, cold-start ties, and <10 candidates
    t0 = parse_mind_timestamp("11/15/2019 08:00:00 AM")
    dev = [
        # Zero-click request: excluded from quality averages, kept in feedback & counted
        ImpressionRecord("dev", "z1", "U1", t0, ("N1", "N2", "N3"), (0, 0, 0)),
        # Multi-click short request (4 candidates < 10)
        ImpressionRecord("dev", "m1", "U2", t0 + 400, ("N1", "N2", "N3", "N4"), (1, 0, 1, 0)),
    ]
    ds = _prep(dev, delays=(300,))
    cfg = BenchmarkConfig(feedback_delay_sec=300, window_sec=86400, seed=42)
    spec = ExperimentSpec("ev", "event_driven", None, "incremental", 300, True, "main_incremental")
    out = run_quality_replay(ds, spec, cfg)
    assert out.total_dev_requests == 2
    assert out.evaluated_requests == 1
    assert out.zero_click_requests == 1
    assert not np.isnan(out.mean_ndcg10)
    assert not np.isnan(out.mean_mrr)

    # Cold-start items must score exactly 0.05 and tie-break purely by tie_keys
    n_zero = np.zeros(3, dtype=np.int64)
    c_zero = np.zeros(3, dtype=np.int64)
    cands = np.array([0, 1, 2], dtype=np.int32)
    scores = score_candidates(cands, n_zero, c_zero, 1.0, 20.0)
    np.testing.assert_allclose(scores, np.full(3, 0.05))
    order = rank_candidates(cands, np.array([30, 10, 20], dtype=np.uint64), n_zero, c_zero, 1.0, 20.0)
    np.testing.assert_array_equal(order, np.array([1, 2, 0]))
