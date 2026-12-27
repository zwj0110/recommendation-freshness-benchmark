"""End-to-end CLI, missing-data guard, report reconstruction, and output sanitization tests."""

from __future__ import annotations

import csv
import getpass
import json
from pathlib import Path

import pytest

from freshness.cli import main


def test_run_fails_explicitly_when_raw_data_missing(tmp_path: Path) -> None:
    empty_data = tmp_path / "raw"
    empty_data.mkdir()
    out_dir = tmp_path / "out"
    with pytest.raises(FileNotFoundError, match="Missing MIND-small"):
        main(["run", "--data-dir", str(empty_data), "--out", str(out_dir)])


def test_demo_and_report_end_to_end_and_sanitized(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    cfg_path = tmp_path / "fast.toml"
    cfg_path.write_text(
        "\n".join(
            [
                "[protocol]",
                "feedback_delay_sec = 300",
                "zero_delay_sec = 0",
                "window_sec = 86400",
                "prior_mean = 0.05",
                "prior_weight = 20.0",
                "[schedule]",
                'incremental_cadences = ["24h", "6h", "60min", "10min", "1min", "event_driven"]',
                'full_recompute_cadences = ["60min", "10min"]',
                'zero_delay_cadences = ["60min", "10min"]',
                'primary_baseline = "60min"',
                'primary_candidate = "10min"',
                "[evaluation]",
                "seed = 42",
                "bootstrap_replicates = 100",
                "ndcg_k = 10",
                "[benchmark]",
                "rounds = 2",
                "warmup_runs = 1",
                "min_measure_cpu_sec = 0.08",
                "max_repeat_count = 500",
                "num_threads = 1",
            ]
        ),
        encoding="utf-8",
    )

    res_dir = Path("results/demo")
    fig_dir = Path("figures/demo")
    assert main(["demo", "--config", str(cfg_path), "--out", str(res_dir)]) == 0
    assert main(["report", "--input", str(res_dir), "--out", str(fig_dir)]) == 0

    manifest = json.loads((res_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["is_synthetic"] is True
    assert manifest["dataset_mode"] == "SYNTHETIC"
    assert manifest["equivalence_checks"]["60min"]["ranking_identical"] is True
    assert manifest["equivalence_checks"]["10min"]["ranking_identical"] is True

    with (res_dir / "quality.csv").open(encoding="utf-8") as f:
        quality_rows = list(csv.DictReader(f))
    assert len(quality_rows) == 10  # 6 main inc + 2 full + 2 zero-delay

    with (res_dir / "runs.csv").open(encoding="utf-8") as f:
        run_rows = list(csv.DictReader(f))
    assert len(run_rows) == 8 * 2 * 2  # 8 configs x 2 paths x 2 rounds
    assert all(float(r["cpu_sec"]) > 0.0 for r in run_rows)
    assert all(float(r["wall_sec"]) > 0.0 for r in run_rows)

    with (res_dir / "summary.csv").open(encoding="utf-8") as f:
        summary_rows = list(csv.DictReader(f))
    assert len(summary_rows) == 16  # 8 configs x 2 paths

    for fig_name in (
        "fig1_quality_vs_staleness.png",
        "fig2_cost_vs_quality.png",
        "fig3_incremental_vs_full.png",
    ):
        fig_path = fig_dir / fig_name
        assert fig_path.is_file()
        assert fig_path.stat().st_size > 10_000

    # Sanitization: ensure no local username or absolute Windows path leaked into any text artifact
    username = getpass.getuser()
    for artifact in (
        res_dir / "manifest.json",
        res_dir / "quality.csv",
        res_dir / "comparisons.csv",
        res_dir / "runs.csv",
        res_dir / "summary.csv",
    ):
        text = artifact.read_text(encoding="utf-8")
        assert username.lower() not in text.lower()
        assert "C:\\" not in text
        assert "C:/" not in text
