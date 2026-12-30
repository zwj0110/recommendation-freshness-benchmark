"""Isolated subprocess performance measurement harness."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

import psutil

from freshness.config import BenchmarkConfig, ExperimentSpec
from freshness.data import PreparedDataset, load_worker_bundle, save_worker_bundle
from freshness.protocol import build_schedule_boundaries
from freshness.replay import run_timed_feature_maintenance, run_timed_full_replay
from freshness.state import create_state

TIMED_PATHS = ("feature_maintenance", "full_replay")

THREAD_ENV_KEYS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def _current_rss_mib() -> float:
    return psutil.Process().memory_info().rss / (1024.0 * 1024.0)


def _peak_rss_mib() -> float:
    mem = psutil.Process().memory_info()
    peak_wset = getattr(mem, "peak_wset", None)
    if peak_wset is not None and peak_wset > 0:
        return float(peak_wset) / (1024.0 * 1024.0)
    try:
        import resource  # type: ignore[import-not-found]

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "darwin":
            return float(usage) / (1024.0 * 1024.0)
        return float(usage) / 1024.0
    except ImportError:
        return float(mem.rss) / (1024.0 * 1024.0)


def execute_worker_measurement(
    *,
    bundle_path: Path,
    period_sec: int | None,
    implementation: str,
    path_name: str,
    window_sec: int,
    prior_alpha: float,
    prior_weight: float,
    warmup_runs: int,
    min_measure_cpu_sec: float,
    max_repeat_count: int,
) -> dict[str, Any]:
    """Run inside an isolated subprocess: load bundle, warmup, calibrate repeats, and time cleanly."""
    bundle = load_worker_bundle(bundle_path)
    boundaries = build_schedule_boundaries(
        start_ts=bundle.start_ts,
        end_ts=bundle.end_ts,
        dev_second_ts=bundle.dev_second_ts,
        period_sec=period_sec,
    )
    rss_before_mb = _current_rss_mib()

    def _run_once() -> tuple[Any, int]:
        if path_name == "feature_maintenance":
            ws = run_timed_feature_maintenance(
                bundle,
                boundaries,
                implementation=implementation,
                window_sec=window_sec,
            )
            return ws, 0
        if path_name == "full_replay":
            ws, scored_rows, _ = run_timed_full_replay(
                bundle,
                boundaries,
                implementation=implementation,
                window_sec=window_sec,
                prior_alpha=prior_alpha,
                prior_weight=prior_weight,
            )
            return ws, scored_rows
        raise ValueError(f"Unknown path '{path_name}'")

    # Untimed warmup pass(es) calibrated with high-resolution monotonic wall clock
    # to prevent coarse OS process_time tick quantization (e.g. 15.625 ms on Windows).
    warmup_wall = 0.0
    last_stats = None
    last_scored = 0
    for _ in range(max(1, warmup_runs)):
        w0 = time.perf_counter()
        last_stats, last_scored = _run_once()
        warmup_wall = time.perf_counter() - w0

    if warmup_wall >= min_measure_cpu_sec:
        repeat_count = 1
    else:
        repeat_count = min(
            max_repeat_count,
            max(1, int(math.ceil(min_measure_cpu_sec / max(warmup_wall, 1e-5)))),
        )

    # Formal timed measurement using whole-block process CPU time & monotonic wall clock.
    # If process_time stays below timer-resolution threshold, increase repeats and re-time cleanly.
    cpu_elapsed = 0.0
    wall_elapsed = 0.0
    while True:
        wall_start = time.perf_counter()
        cpu_start = time.process_time()
        for _ in range(repeat_count):
            last_stats, last_scored = _run_once()
        cpu_elapsed = time.process_time() - cpu_start
        wall_elapsed = time.perf_counter() - wall_start
        if cpu_elapsed >= min(0.08, min_measure_cpu_sec * 0.5) or repeat_count >= max_repeat_count:
            break
        repeat_count = min(max_repeat_count, max(repeat_count * 2, repeat_count + 1))

    cpu_sec = cpu_elapsed / repeat_count
    wall_sec = wall_elapsed / repeat_count

    # Measure initial build cost separately (already included once in cpu_sec / wall_sec above)
    stream = bundle.to_feedback_stream()
    iw_warm = time.perf_counter()
    st_warm = create_state(implementation, stream=stream, window_sec=window_sec)
    st_warm.init(bundle.start_ts)
    init_warm_wall = time.perf_counter() - iw_warm

    target_init_sec = min_measure_cpu_sec * 0.5
    init_repeats = (
        1
        if init_warm_wall >= target_init_sec
        else min(
            max_repeat_count,
            max(1, int(math.ceil(target_init_sec / max(init_warm_wall, 1e-5)))),
        )
    )
    init_cpu_elapsed = 0.0
    init_wall_elapsed = 0.0
    while True:
        iw0 = time.perf_counter()
        ic0 = time.process_time()
        for _ in range(init_repeats):
            st_tmp = create_state(implementation, stream=stream, window_sec=window_sec)
            st_tmp.init(bundle.start_ts)
        init_cpu_elapsed = time.process_time() - ic0
        init_wall_elapsed = time.perf_counter() - iw0
        if init_cpu_elapsed >= min(0.05, target_init_sec * 0.5) or init_repeats >= max_repeat_count:
            break
        init_repeats = min(max_repeat_count, max(init_repeats * 2, init_repeats + 1))
    init_cpu_sec = init_cpu_elapsed / init_repeats
    init_wall_sec = init_wall_elapsed / init_repeats

    peak_rss_mb = max(rss_before_mb, _current_rss_mib(), _peak_rss_mib())
    per_10k_factor = 10000.0 / float(bundle.total_dev_requests)

    return {
        "cpu_sec": cpu_sec,
        "wall_sec": wall_sec,
        "cpu_sec_per_10k": cpu_sec * per_10k_factor,
        "wall_sec_per_10k": wall_sec * per_10k_factor,
        "init_cpu_sec": init_cpu_sec,
        "init_wall_sec": init_wall_sec,
        "init_cpu_sec_per_10k": init_cpu_sec * per_10k_factor,
        "repeat_count": repeat_count,
        "init_repeat_count": init_repeats,
        "rss_before_mb": rss_before_mb,
        "peak_rss_mb": peak_rss_mb,
        "refresh_count": last_stats.refresh_count,
        "init_rows_processed": last_stats.init_rows_processed,
        "added_rows_processed": last_stats.added_rows_processed,
        "expired_rows_processed": last_stats.expired_rows_processed,
        "rescanned_rows_processed": last_stats.rescanned_rows_processed,
        "total_rows_processed": last_stats.total_rows_processed,
        "scored_candidate_rows": last_scored,
    }


def run_isolated_benchmarks(
    dataset: PreparedDataset,
    specs: list[ExperimentSpec],
    cfg: BenchmarkConfig,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run all cost-measured (config, path) pairs in isolated subprocesses across shuffled rounds."""
    cost_specs = [s for s in specs if s.measure_cost]
    env = os.environ.copy()
    for key in THREAD_ENV_KEYS:
        env[key] = str(cfg.num_threads)

    runs_rows: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="freshness_bench_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        bundle_by_key: dict[str, Path] = {}
        for spec in cost_specs:
            key = "observed" if dataset.uses_observed_arrival(spec) else f"d{spec.delay_sec}"
            if key not in bundle_by_key:
                bpath = tmp_dir / f"bundle_{key}.npz"
                save_worker_bundle(
                    bpath,
                    dataset,
                    delay_sec=spec.delay_sec,
                    stream=dataset.stream_for_spec(spec),
                )
                bundle_by_key[key] = bpath

        for round_idx in range(1, cfg.rounds + 1):
            tasks = [(spec, path_name) for spec in cost_specs for path_name in TIMED_PATHS]
            rng = random.Random(cfg.seed + round_idx)
            rng.shuffle(tasks)

            for order_idx, (spec, path_name) in enumerate(tasks, start=1):
                bundle_key = "observed" if dataset.uses_observed_arrival(spec) else f"d{spec.delay_sec}"
                cmd = [
                    sys.executable,
                    "-m",
                    "freshness",
                    "_worker",
                    "--bundle",
                    str(bundle_by_key[bundle_key]),
                    "--period-sec",
                    "none" if spec.period_sec is None else str(spec.period_sec),
                    "--implementation",
                    spec.implementation,
                    "--path",
                    path_name,
                    "--window-sec",
                    str(cfg.window_sec),
                    "--prior-alpha",
                    repr(cfg.prior_alpha),
                    "--prior-weight",
                    repr(cfg.prior_weight),
                    "--warmup-runs",
                    str(cfg.warmup_runs),
                    "--min-measure-cpu-sec",
                    repr(cfg.min_measure_cpu_sec),
                    "--max-repeat-count",
                    str(cfg.max_repeat_count),
                ]
                proc = subprocess.run(
                    cmd,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"Benchmark worker failed for {spec.config_id} ({path_name}) round {round_idx}: "
                        f"{proc.stderr.strip()}"
                    )
                payload = json.loads(proc.stdout.strip())
                runs_rows.append(
                    {
                        "round": round_idx,
                        "execution_order": order_idx,
                        "config_id": spec.config_id,
                        "group": spec.group,
                        "cadence": spec.cadence,
                        "period_sec": "" if spec.period_sec is None else spec.period_sec,
                        "implementation": spec.implementation,
                        "delay_sec": dataset.delay_label(spec),
                        "path": path_name,
                        "total_dev_requests": dataset.total_dev_requests,
                        **payload,
                    }
                )

    # Aggregate strictly by (config_id, path) so distinct delays or implementations are never mixed
    summary_rows: list[dict[str, Any]] = []
    for spec in cost_specs:
        for path_name in TIMED_PATHS:
            group_rows = [
                r for r in runs_rows if r["config_id"] == spec.config_id and r["path"] == path_name
            ]
            if not group_rows:
                continue

            def _agg(field: str) -> tuple[float, float, float]:
                vals = [float(r[field]) for r in group_rows]
                return (statistics.median(vals), min(vals), max(vals))

            cpu_med, cpu_min, cpu_max = _agg("cpu_sec")
            cpu10k_med, cpu10k_min, cpu10k_max = _agg("cpu_sec_per_10k")
            wall_med, wall_min, wall_max = _agg("wall_sec")
            wall10k_med, wall10k_min, wall10k_max = _agg("wall_sec_per_10k")
            init_cpu_med, init_cpu_min, init_cpu_max = _agg("init_cpu_sec")
            init10k_med, _, _ = _agg("init_cpu_sec_per_10k")
            rss_med, rss_min, rss_max = _agg("peak_rss_mb")
            rss_before_med, _, _ = _agg("rss_before_mb")

            first = group_rows[0]
            summary_rows.append(
                {
                    "config_id": spec.config_id,
                    "group": spec.group,
                    "cadence": spec.cadence,
                    "period_sec": "" if spec.period_sec is None else spec.period_sec,
                    "implementation": spec.implementation,
                    "delay_sec": dataset.delay_label(spec),
                    "path": path_name,
                    "rounds": len(group_rows),
                    "total_dev_requests": dataset.total_dev_requests,
                    "cpu_sec_median": cpu_med,
                    "cpu_sec_min": cpu_min,
                    "cpu_sec_max": cpu_max,
                    "cpu_sec_per_10k_median": cpu10k_med,
                    "cpu_sec_per_10k_min": cpu10k_min,
                    "cpu_sec_per_10k_max": cpu10k_max,
                    "wall_sec_median": wall_med,
                    "wall_sec_min": wall_min,
                    "wall_sec_max": wall_max,
                    "wall_sec_per_10k_median": wall10k_med,
                    "wall_sec_per_10k_min": wall10k_min,
                    "wall_sec_per_10k_max": wall10k_max,
                    "init_cpu_sec_median": init_cpu_med,
                    "init_cpu_sec_min": init_cpu_min,
                    "init_cpu_sec_max": init_cpu_max,
                    "init_cpu_sec_per_10k_median": init10k_med,
                    "rss_before_mb_median": rss_before_med,
                    "peak_rss_mb_median": rss_med,
                    "peak_rss_mb_min": rss_min,
                    "peak_rss_mb_max": rss_max,
                    "refresh_count": int(first["refresh_count"]),
                    "init_rows_processed": int(first["init_rows_processed"]),
                    "added_rows_processed": int(first["added_rows_processed"]),
                    "expired_rows_processed": int(first["expired_rows_processed"]),
                    "rescanned_rows_processed": int(first["rescanned_rows_processed"]),
                    "total_rows_processed": int(first["total_rows_processed"]),
                    "scored_candidate_rows": int(first["scored_candidate_rows"]),
                }
            )

    return runs_rows, summary_rows
