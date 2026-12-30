"""Command-line interface for running synthetic demo, MIND-small benchmark, and figure generation."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

from freshness.benchmark import execute_worker_measurement, run_isolated_benchmarks
from freshness.config import BenchmarkConfig, build_experiment_specs, load_config
from freshness.data import PreparedDataset, load_mind_small_dataset, load_tabular_dataset
from freshness.envinfo import collect_sanitized_environment, to_portable_relpath
from freshness.metrics import paired_user_bootstrap
from freshness.replay import QualityOutcome, run_quality_replay
from freshness.report import generate_figures
from freshness.synthetic import generate_synthetic_dataset


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path.as_posix()}")
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _execute_full_pipeline(
    dataset: PreparedDataset,
    cfg: BenchmarkConfig,
    out_dir: Path,
    portable_command: str,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = build_experiment_specs(cfg)

    # 1. Quality replays across all 10 configs (6 main incremental + 2 full + 2 zero-delay)
    outcomes: dict[str, QualityOutcome] = {}
    for spec in specs:
        outcomes[spec.config_id] = run_quality_replay(dataset, spec, cfg, check_invariants=True)

    # 2. Strict alignment & exact incremental-vs-full equivalence checks before cost analysis
    ref_align = dataset.dev_alignment_sha256
    for cid, out in outcomes.items():
        if out.dev_alignment_sha256 != ref_align:
            raise AssertionError(f"Request/candidate alignment mismatch for {cid}.")

    equivalence_checks: dict[str, Any] = {}
    for cadence in cfg.full_recompute_cadences:
        inc_id = f"{cadence}_inc"
        full_id = f"{cadence}_full"
        inc_out = outcomes[inc_id]
        full_out = outcomes[full_id]
        if inc_out.final_state_sha256 != full_out.final_state_sha256:
            raise AssertionError(
                f"State mismatch between {inc_id} and {full_id}: "
                f"{inc_out.final_state_sha256} != {full_out.final_state_sha256}"
            )
        if inc_out.ranking_sha256 != full_out.ranking_sha256:
            raise AssertionError(
                f"Ranking mismatch between {inc_id} and {full_id}: "
                f"{inc_out.ranking_sha256} != {full_out.ranking_sha256}"
            )
        equivalence_checks[cadence] = {
            "incremental_config": inc_id,
            "full_config": full_id,
            "state_identical": True,
            "ranking_identical": True,
            "abs_ndcg10_diff": abs(inc_out.mean_ndcg10 - full_out.mean_ndcg10),
            "abs_mrr_diff": abs(inc_out.mean_mrr - full_out.mean_mrr),
            "ranking_sha256": inc_out.ranking_sha256,
        }

    # 3. Isolated subprocess timing benchmarks for the 8 cost-measured configs x 2 paths x rounds
    runs_rows, bench_summary_rows = run_isolated_benchmarks(dataset, specs, cfg)

    # Index benchmark summary by (config_id, path)
    fm_by_cid = {
        r["config_id"]: r for r in bench_summary_rows if r["path"] == "feature_maintenance"
    }
    fr_by_cid = {
        r["config_id"]: r for r in bench_summary_rows if r["path"] == "full_replay"
    }

    # 4. Build quality.csv (all 10 configs)
    quality_rows: list[dict[str, Any]] = []
    for spec in specs:
        out = outcomes[spec.config_id]
        quality_rows.append(
            {
                "config_id": spec.config_id,
                "group": spec.group,
                "cadence": spec.cadence,
                "period_sec": "" if spec.period_sec is None else spec.period_sec,
                "implementation": spec.implementation,
                "delay_sec": dataset.delay_label(spec),
                "total_dev_requests": out.total_dev_requests,
                "evaluated_requests": out.evaluated_requests,
                "zero_click_requests": out.zero_click_requests,
                "mean_ndcg10": f"{out.mean_ndcg10:.6f}",
                "mean_mrr": f"{out.mean_mrr:.6f}",
                "mean_snapshot_age_sec": f"{out.mean_snapshot_age_sec:.3f}",
                "p95_snapshot_age_sec": f"{out.p95_snapshot_age_sec:.3f}",
                "mean_effective_age_sec": f"{out.mean_effective_age_sec:.3f}",
                "p95_effective_age_sec": f"{out.p95_effective_age_sec:.3f}",
                "cold_start_candidate_rate": f"{out.cold_start_candidate_rate:.6f}",
                "all_cold_request_rate": f"{out.all_cold_request_rate:.6f}",
                "requests_with_ties_rate": f"{out.requests_with_ties_rate:.6f}",
                "tied_candidate_rate": f"{out.tied_candidate_rate:.6f}",
                "refresh_count": out.workload.refresh_count,
                "ranking_sha256": out.ranking_sha256,
            }
        )

    # 5. Build comparisons.csv (paired user-clustered bootstrap + cost diffs & multipliers)
    comparison_pairs: list[tuple[str, str, str, str]] = [
        (
            f"{cfg.primary_candidate}_inc_vs_{cfg.primary_baseline}_inc",
            f"{cfg.primary_candidate}_inc",
            f"{cfg.primary_baseline}_inc",
            "primary_freshness_comparison",
        ),
        (
            f"{cfg.primary_candidate}_inc_d0_vs_{cfg.primary_baseline}_inc_d0",
            f"{cfg.primary_candidate}_inc_d0",
            f"{cfg.primary_baseline}_inc_d0",
            "zero_delay_sensitivity_check",
        ),
    ]
    for cadence in cfg.incremental_cadences:
        if cadence not in (cfg.primary_baseline, cfg.primary_candidate):
            comparison_pairs.append(
                (
                    f"{cadence}_inc_vs_{cfg.primary_baseline}_inc",
                    f"{cadence}_inc",
                    f"{cfg.primary_baseline}_inc",
                    "cadence_vs_baseline",
                )
            )
    for cadence in cfg.full_recompute_cadences:
        comparison_pairs.append(
            (
                f"{cadence}_full_vs_{cadence}_inc",
                f"{cadence}_full",
                f"{cadence}_inc",
                "implementation_comparison",
            )
        )

    comparison_rows: list[dict[str, Any]] = []
    for comp_id, cand_id, base_id, comp_type in comparison_pairs:
        cand_out = outcomes[cand_id]
        base_out = outcomes[base_id]
        if not (cand_out.valid_mask == base_out.valid_mask).all():
            raise AssertionError(f"Evaluated mask mismatch between {cand_id} and {base_id}")

        ndcg_boot = paired_user_bootstrap(
            user_idx=dataset.dev_user_idx,
            metric_candidate=cand_out.per_req_ndcg,
            metric_baseline=base_out.per_req_ndcg,
            valid_mask=cand_out.valid_mask,
            n_replicates=cfg.bootstrap_replicates,
            seed=cfg.seed,
        )
        mrr_boot = paired_user_bootstrap(
            user_idx=dataset.dev_user_idx,
            metric_candidate=cand_out.per_req_mrr,
            metric_baseline=base_out.per_req_mrr,
            valid_mask=cand_out.valid_mask,
            n_replicates=cfg.bootstrap_replicates,
            seed=cfg.seed,
        )

        # Cost diff & ratio when both sides were benchmarked
        fm_delta = ""
        fm_ratio = ""
        fr_delta = ""
        fr_ratio = ""
        if cand_id in fm_by_cid and base_id in fm_by_cid:
            c_fm = float(fm_by_cid[cand_id]["cpu_sec_per_10k_median"])
            b_fm = float(fm_by_cid[base_id]["cpu_sec_per_10k_median"])
            fm_delta = f"{c_fm - b_fm:.6f}"
            fm_ratio = f"{c_fm / b_fm:.4f}" if b_fm > 1e-12 else ""

            c_fr = float(fr_by_cid[cand_id]["cpu_sec_per_10k_median"])
            b_fr = float(fr_by_cid[base_id]["cpu_sec_per_10k_median"])
            fr_delta = f"{c_fr - b_fr:.6f}"
            fr_ratio = f"{c_fr / b_fr:.4f}" if b_fr > 1e-12 else ""

        comparison_rows.append(
            {
                "comparison_id": comp_id,
                "comparison_type": comp_type,
                "candidate_config": cand_id,
                "baseline_config": base_id,
                "delay_sec": dataset.delay_label(cand_out.spec),
                "n_users": ndcg_boot.n_users,
                "n_requests": ndcg_boot.n_requests,
                "candidate_ndcg10": f"{cand_out.mean_ndcg10:.6f}",
                "baseline_ndcg10": f"{base_out.mean_ndcg10:.6f}",
                "delta_ndcg10": f"{ndcg_boot.delta:.6f}",
                "ndcg10_ci_low": f"{ndcg_boot.ci_low:.6f}",
                "ndcg10_ci_high": f"{ndcg_boot.ci_high:.6f}",
                "ndcg10_crosses_zero": str(ndcg_boot.crosses_zero).lower(),
                "candidate_mrr": f"{cand_out.mean_mrr:.6f}",
                "baseline_mrr": f"{base_out.mean_mrr:.6f}",
                "delta_mrr": f"{mrr_boot.delta:.6f}",
                "mrr_ci_low": f"{mrr_boot.ci_low:.6f}",
                "mrr_ci_high": f"{mrr_boot.ci_high:.6f}",
                "mrr_crosses_zero": str(mrr_boot.crosses_zero).lower(),
                "delta_fm_cpu_per_10k": fm_delta,
                "fm_cpu_ratio": fm_ratio,
                "delta_fr_cpu_per_10k": fr_delta,
                "fr_cpu_ratio": fr_ratio,
            }
        )

    # 6. Merge quality/staleness columns into summary.csv (one row per cost-measured config x path)
    merged_summary_rows: list[dict[str, Any]] = []
    for row in bench_summary_rows:
        out = outcomes[row["config_id"]]
        merged_summary_rows.append(
            {
                "config_id": row["config_id"],
                "group": row["group"],
                "cadence": row["cadence"],
                "period_sec": row["period_sec"],
                "implementation": row["implementation"],
                "delay_sec": row["delay_sec"],
                "path": row["path"],
                "rounds": row["rounds"],
                "total_dev_requests": row["total_dev_requests"],
                "evaluated_requests": out.evaluated_requests,
                "mean_ndcg10": f"{out.mean_ndcg10:.6f}",
                "mean_mrr": f"{out.mean_mrr:.6f}",
                "mean_snapshot_age_sec": f"{out.mean_snapshot_age_sec:.3f}",
                "p95_snapshot_age_sec": f"{out.p95_snapshot_age_sec:.3f}",
                "mean_effective_age_sec": f"{out.mean_effective_age_sec:.3f}",
                "p95_effective_age_sec": f"{out.p95_effective_age_sec:.3f}",
                "cold_start_candidate_rate": f"{out.cold_start_candidate_rate:.6f}",
                "cpu_sec_median": f"{row['cpu_sec_median']:.6f}",
                "cpu_sec_min": f"{row['cpu_sec_min']:.6f}",
                "cpu_sec_max": f"{row['cpu_sec_max']:.6f}",
                "cpu_sec_per_10k_median": f"{row['cpu_sec_per_10k_median']:.6f}",
                "cpu_sec_per_10k_min": f"{row['cpu_sec_per_10k_min']:.6f}",
                "cpu_sec_per_10k_max": f"{row['cpu_sec_per_10k_max']:.6f}",
                "wall_sec_median": f"{row['wall_sec_median']:.6f}",
                "wall_sec_min": f"{row['wall_sec_min']:.6f}",
                "wall_sec_max": f"{row['wall_sec_max']:.6f}",
                "wall_sec_per_10k_median": f"{row['wall_sec_per_10k_median']:.6f}",
                "wall_sec_per_10k_min": f"{row['wall_sec_per_10k_min']:.6f}",
                "wall_sec_per_10k_max": f"{row['wall_sec_per_10k_max']:.6f}",
                "init_cpu_sec_median": f"{row['init_cpu_sec_median']:.6f}",
                "init_cpu_sec_per_10k_median": f"{row['init_cpu_sec_per_10k_median']:.6f}",
                "rss_before_mb_median": f"{row['rss_before_mb_median']:.2f}",
                "peak_rss_mb_median": f"{row['peak_rss_mb_median']:.2f}",
                "peak_rss_mb_min": f"{row['peak_rss_mb_min']:.2f}",
                "peak_rss_mb_max": f"{row['peak_rss_mb_max']:.2f}",
                "refresh_count": row["refresh_count"],
                "init_rows_processed": row["init_rows_processed"],
                "added_rows_processed": row["added_rows_processed"],
                "expired_rows_processed": row["expired_rows_processed"],
                "rescanned_rows_processed": row["rescanned_rows_processed"],
                "total_rows_processed": row["total_rows_processed"],
                "scored_candidate_rows": row["scored_candidate_rows"],
            }
        )

    # Format floats cleanly in runs.csv as well
    formatted_runs: list[dict[str, Any]] = []
    for r in runs_rows:
        formatted_runs.append(
            {
                **r,
                "cpu_sec": f"{r['cpu_sec']:.6f}",
                "wall_sec": f"{r['wall_sec']:.6f}",
                "cpu_sec_per_10k": f"{r['cpu_sec_per_10k']:.6f}",
                "wall_sec_per_10k": f"{r['wall_sec_per_10k']:.6f}",
                "init_cpu_sec": f"{r['init_cpu_sec']:.6f}",
                "init_wall_sec": f"{r['init_wall_sec']:.6f}",
                "init_cpu_sec_per_10k": f"{r['init_cpu_sec_per_10k']:.6f}",
                "rss_before_mb": f"{r['rss_before_mb']:.2f}",
                "peak_rss_mb": f"{r['peak_rss_mb']:.2f}",
            }
        )

    _write_csv(out_dir / "quality.csv", quality_rows)
    _write_csv(out_dir / "comparisons.csv", comparison_rows)
    _write_csv(out_dir / "runs.csv", formatted_runs)
    _write_csv(out_dir / "summary.csv", merged_summary_rows)

    manifest = {
        "dataset_mode": dataset.dataset_mode,
        "is_synthetic": dataset.dataset_mode == "SYNTHETIC",
        "command": portable_command,
        "output_dir": to_portable_relpath(out_dir),
        "config": cfg.to_dict(),
        "environment": collect_sanitized_environment(cfg.num_threads),
        "input_sources": dataset.input_sources,
        "split_stats": dataset.split_stats,
        "overlap_report": dataset.overlap_report,
        "dev_alignment_sha256": dataset.dev_alignment_sha256,
        "equivalence_checks": equivalence_checks,
        "artifacts": {
            "quality_csv": "quality.csv",
            "comparisons_csv": "comparisons.csv",
            "runs_csv": "runs.csv",
            "summary_csv": "summary.csv",
        },
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m freshness",
        description="Recommendation feature freshness vs. computing cost offline replay benchmark.",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_demo = sub.add_parser("demo", help="Run full pipeline on deterministic SYNTHETIC data offline.")
    p_demo.add_argument("--config", type=Path, default=None, help="Optional TOML config path.")
    p_demo.add_argument("--out", type=Path, required=True, help="Output directory for synthetic results.")

    p_run = sub.add_parser(
        "run",
        help="Run full benchmark on local MIND-small data or generic CSV/TSV/Parquet logs.",
    )
    p_run.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Directory holding MINDsmall zips or train/dev behaviors.tsv.",
    )
    p_run.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Single generic CSV/TSV/Parquet file (required columns: timestamp, user_id, item_id, label).",
    )
    p_run.add_argument(
        "--train",
        type=Path,
        default=None,
        help="Training split CSV/TSV/Parquet file (must be paired with --dev).",
    )
    p_run.add_argument(
        "--dev",
        type=Path,
        default=None,
        help="Evaluation/dev split CSV/TSV/Parquet file (must be paired with --train).",
    )
    p_run.add_argument(
        "--dataset-name",
        type=str,
        default=None,
        help="Optional display name for custom CSV/Parquet datasets (default: input file stem).",
    )
    p_run.add_argument(
        "--eval-fraction",
        type=float,
        default=0.3,
        help="Chronological dev fraction for single-file --input without a 'split' column (default: 0.3).",
    )
    p_run.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional path to TOML config (defaults to configs/main.toml if present, else built-in defaults).",
    )
    p_run.add_argument("--out", type=Path, required=True, help="Output directory for benchmark results.")

    p_report = sub.add_parser("report", help="Generate figures solely from saved result CSV/JSON files.")
    p_report.add_argument("--input", type=Path, required=True, help="Result directory containing manifest.json and CSVs.")
    p_report.add_argument("--out", type=Path, required=True, help="Output directory for PNG figures.")

    p_worker = sub.add_parser("_worker", help=argparse.SUPPRESS)
    p_worker.add_argument("--bundle", type=Path, required=True)
    p_worker.add_argument("--period-sec", type=str, required=True)
    p_worker.add_argument("--implementation", type=str, required=True)
    p_worker.add_argument("--path", type=str, required=True)
    p_worker.add_argument("--window-sec", type=int, required=True)
    p_worker.add_argument("--prior-alpha", type=float, required=True)
    p_worker.add_argument("--prior-weight", type=float, required=True)
    p_worker.add_argument("--warmup-runs", type=int, required=True)
    p_worker.add_argument("--min-measure-cpu-sec", type=float, required=True)
    p_worker.add_argument("--max-repeat-count", type=int, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.subcommand == "_worker":
        period_sec = None if args.period_sec.lower() == "none" else int(args.period_sec)
        result = execute_worker_measurement(
            bundle_path=args.bundle,
            period_sec=period_sec,
            implementation=args.implementation,
            path_name=args.path,
            window_sec=args.window_sec,
            prior_alpha=args.prior_alpha,
            prior_weight=args.prior_weight,
            warmup_runs=args.warmup_runs,
            min_measure_cpu_sec=args.min_measure_cpu_sec,
            max_repeat_count=args.max_repeat_count,
        )
        print(json.dumps(result))
        return 0

    if args.subcommand == "demo":
        cfg_path = args.config
        if cfg_path is None and Path("configs/main.toml").is_file():
            cfg_path = Path("configs/main.toml")
        cfg = load_config(cfg_path)
        delays = sorted({cfg.feedback_delay_sec, cfg.zero_delay_sec})
        dataset = generate_synthetic_dataset(
            delays_sec=delays,
            window_sec=cfg.window_sec,
            seed=cfg.seed,
        )
        portable_out = to_portable_relpath(args.out)
        cmd_str = f"python -m freshness demo --out {portable_out}"
        if cfg_path is not None:
            cmd_str = f"python -m freshness demo --config {to_portable_relpath(cfg_path)} --out {portable_out}"
        _execute_full_pipeline(dataset, cfg, args.out, portable_command=cmd_str)
        print(f"[SYNTHETIC] Demo results written to {portable_out}")
        return 0

    if args.subcommand == "run":
        has_mind = args.data_dir is not None
        has_single = args.input is not None
        has_pair = args.train is not None or args.dev is not None
        if sum((has_mind, has_single, has_pair)) != 1:
            parser.error("Provide exactly one input mode: --data-dir, --input, or --train + --dev.")
        if has_pair and (args.train is None or args.dev is None):
            parser.error("--train and --dev must be provided together.")

        cfg_path = args.config
        if cfg_path is None and Path("configs/main.toml").is_file():
            cfg_path = Path("configs/main.toml")
        cfg = load_config(cfg_path)
        delays = sorted({cfg.feedback_delay_sec, cfg.zero_delay_sec})
        portable_out = to_portable_relpath(args.out)

        if has_mind:
            dataset = load_mind_small_dataset(
                data_dir=args.data_dir,
                delays_sec=delays,
                window_sec=cfg.window_sec,
                seed=cfg.seed,
                allow_train_dev_overlap=cfg.allow_train_dev_overlap,
            )
            cmd_parts = [
                "python -m freshness run",
                f"--data-dir {to_portable_relpath(args.data_dir)}",
            ]
        elif has_single:
            dataset = load_tabular_dataset(
                input_path=args.input,
                dataset_name=args.dataset_name,
                eval_fraction=args.eval_fraction,
                delays_sec=delays,
                window_sec=cfg.window_sec,
                seed=cfg.seed,
                allow_train_dev_overlap=cfg.allow_train_dev_overlap,
            )
            cmd_parts = [
                "python -m freshness run",
                f"--input {to_portable_relpath(args.input)}",
            ]
        else:
            dataset = load_tabular_dataset(
                train_path=args.train,
                dev_path=args.dev,
                dataset_name=args.dataset_name,
                delays_sec=delays,
                window_sec=cfg.window_sec,
                seed=cfg.seed,
                allow_train_dev_overlap=cfg.allow_train_dev_overlap,
            )
            cmd_parts = [
                "python -m freshness run",
                f"--train {to_portable_relpath(args.train)}",
                f"--dev {to_portable_relpath(args.dev)}",
            ]

        if cfg_path is not None:
            cmd_parts.append(f"--config {to_portable_relpath(cfg_path)}")
        cmd_parts.append(f"--out {portable_out}")
        cmd_str = " ".join(cmd_parts)
        _execute_full_pipeline(dataset, cfg, args.out, portable_command=cmd_str)
        print(f"[{dataset.dataset_mode}] Results written to {portable_out}")
        return 0

    if args.subcommand == "report":
        paths = generate_figures(args.input, args.out)
        rel_out = to_portable_relpath(args.out)
        print(f"Generated {len(paths)} figures in {rel_out}")
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
