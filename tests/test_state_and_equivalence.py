"""Boundary-by-boundary incremental vs. full state equivalence and determinism tests."""

from __future__ import annotations

import numpy as np
import pytest

from freshness.config import BenchmarkConfig, CADENCE_TO_SECONDS, ExperimentSpec
from freshness.protocol import build_schedule_boundaries
from freshness.replay import run_quality_replay
from freshness.state import FullRecomputeState, IncrementalState, assert_count_invariants
from freshness.synthetic import generate_synthetic_dataset


@pytest.mark.parametrize("cadence", ["24h", "6h", "60min", "10min", "1min", "event_driven"])
def test_incremental_equals_full_at_every_boundary_on_random_stream(cadence: str) -> None:
    """Compare incremental and full counts at EVERY single boundary on a random multi-day stream."""
    ds = generate_synthetic_dataset(
        delays_sec=(0, 300),
        window_sec=86400,
        seed=123,
        n_train=180,
        n_dev=150,
        n_users=40,
        n_evergreen=25,
        n_burst_articles=60,
    )
    stream = ds.feedback_streams[300]
    period_sec = CADENCE_TO_SECONDS[cadence]
    boundaries = build_schedule_boundaries(ds.start_ts, ds.end_ts, ds.dev_second_ts, period_sec)

    inc = IncrementalState(stream, window_sec=86400)
    full = FullRecomputeState(stream, window_sec=86400)
    inc.init(ds.start_ts)
    full.init(ds.start_ts)

    assert_count_invariants(inc.n, inc.c)
    np.testing.assert_array_equal(inc.n, full.n)
    np.testing.assert_array_equal(inc.c, full.c)

    for b in boundaries.tolist():
        inc.advance(b)
        full.advance(b)
        assert_count_invariants(inc.n, inc.c)
        np.testing.assert_array_equal(inc.n, full.n)
        np.testing.assert_array_equal(inc.c, full.c)


def test_quality_and_rankings_identical_across_implementations_and_repeated_runs() -> None:
    """Fixed input + seed must be repeatable and exact between incremental and full."""
    ds = generate_synthetic_dataset(
        delays_sec=(300,),
        window_sec=86400,
        seed=42,
        n_train=250,
        n_dev=200,
        n_users=50,
        n_evergreen=30,
        n_burst_articles=80,
    )
    cfg = BenchmarkConfig(feedback_delay_sec=300, window_sec=86400, seed=42)

    for cadence, period in (("60min", 3600), ("10min", 600)):
        spec_inc = ExperimentSpec(f"{cadence}_inc", cadence, period, "incremental", 300, True, "main_incremental")
        spec_full = ExperimentSpec(f"{cadence}_full", cadence, period, "full", 300, True, "full_recompute")

        out_inc_1 = run_quality_replay(ds, spec_inc, cfg)
        out_inc_2 = run_quality_replay(ds, spec_inc, cfg)
        out_full = run_quality_replay(ds, spec_full, cfg)

        assert out_inc_1.ranking_sha256 == out_inc_2.ranking_sha256 == out_full.ranking_sha256
        assert out_inc_1.final_state_sha256 == out_full.final_state_sha256
        assert out_inc_1.mean_ndcg10 == out_inc_2.mean_ndcg10 == out_full.mean_ndcg10
        assert out_inc_1.mean_mrr == out_inc_2.mean_mrr == out_full.mean_mrr
