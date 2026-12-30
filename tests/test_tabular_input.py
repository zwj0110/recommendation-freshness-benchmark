from __future__ import annotations

import builtins
import csv
import json
import os
from pathlib import Path

import pytest

from freshness.cli import main as cli_main
from freshness.config import BenchmarkConfig, build_experiment_specs
from freshness.data import load_tabular_dataset, parse_generic_timestamp
from freshness.replay import run_quality_replay


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _sample_tabular_rows(*, include_arrival: bool = False, include_request_id: bool = False, include_split: bool = False) -> tuple[list[str], list[dict[str, object]]]:
    base_ts = 1735689600  # 2025-01-01T00:00:00Z
    fieldnames = ["timestamp", "user_id", "item_id", "label"]
    if include_request_id:
        fieldnames.append("request_id")
    if include_arrival:
        fieldnames.append("arrival_time")
    if include_split:
        fieldnames.append("split")

    rows: list[dict[str, object]] = []
    # Day 1 (train): 20 requests across 20 hours; item_hot gets clicks
    for h in range(20):
        t = base_ts + h * 3600 + 120
        uid = f"U{h % 5}"
        req_id = f"tr_{h}"
        for idx, (item, lbl, lag) in enumerate(
            [("item_hot", 1, 90), ("item_mid", h % 2, 240), ("item_cold", 0, 60)]
        ):
            r: dict[str, object] = {
                "timestamp": t if h % 2 == 0 else f"2025-01-01T{h:02d}:02:00Z",
                "user_id": uid,
                "item_id": item,
                "label": lbl,
            }
            if include_request_id:
                r["request_id"] = req_id
            if include_arrival:
                r["arrival_time"] = t + lag + idx * 30
            if include_split:
                r["split"] = "train"
            rows.append(r)

    # Day 2 (dev): 12 requests across 12 hours; preference shifts to item_rising after hour 2
    day2 = base_ts + 86400
    for h in range(12):
        t = day2 + h * 3600 + 300
        uid = f"U{h % 4}"
        req_id = f"dv_{h}"
        cands = [
            ("item_hot", 1 if h < 2 else 0, 120),
            ("item_rising", 0 if h < 2 else 1, 45),
            ("item_cold", 0, 600),
        ]
        for item, lbl, lag in cands:
            r = {
                "timestamp": t,
                "user_id": uid,
                "item_id": item,
                "label": lbl,
            }
            if include_request_id:
                r["request_id"] = req_id
            if include_arrival:
                r["arrival_time"] = t + lag
            if include_split:
                r["split"] = "dev"
            rows.append(r)

    return fieldnames, rows


def test_parse_generic_timestamp_formats() -> None:
    expected = 1735689600  # 2025-01-01T00:00:00Z
    assert parse_generic_timestamp(expected) == expected
    assert parse_generic_timestamp(float(expected)) == expected
    assert parse_generic_timestamp(str(expected)) == expected
    assert parse_generic_timestamp("2025-01-01T00:00:00Z") == expected
    assert parse_generic_timestamp("2025-01-01 00:00:00") == expected
    assert parse_generic_timestamp("2025-01-01T08:00:00+08:00") == expected
    with pytest.raises(ValueError):
        parse_generic_timestamp(True)
    with pytest.raises(ValueError):
        parse_generic_timestamp(-5)


def test_minimal_csv_auto_grouping_and_chronological_split(tmp_path: Path) -> None:
    csv_path = tmp_path / "custom_feed.csv"
    fieldnames, rows = _sample_tabular_rows()
    _write_csv(csv_path, fieldnames, rows)

    ds = load_tabular_dataset(
        input_path=csv_path,
        delays_sec=[0, 300],
        window_sec=86400,
        seed=42,
        eval_fraction=0.35,
    )

    assert ds.dataset_mode == "custom_feed"
    assert ds.input_sources["grouping_key"] == "(user_id, timestamp)"
    assert ds.input_sources["arrival_time_mode"] == "constant_delay"
    assert ds.overlap_report["train_requests_at_or_after_dev_min"] == 0
    assert ds.split_stats["train"]["request_count"] > 0
    assert ds.split_stats["dev"]["request_count"] > 0
    assert ds.split_stats["train"]["end_ts"] < ds.split_stats["dev"]["start_ts"]


def test_single_timestamp_auto_split_raises(tmp_path: Path) -> None:
    csv_path = tmp_path / "same_ts.csv"
    _write_csv(
        csv_path,
        ["timestamp", "user_id", "item_id", "label"],
        [
            {"timestamp": 1735689600, "user_id": "u1", "item_id": "a", "label": 1},
            {"timestamp": 1735689600, "user_id": "u2", "item_id": "b", "label": 0},
        ],
    )
    with pytest.raises(ValueError, match="single timestamp"):
        load_tabular_dataset(input_path=csv_path, delays_sec=[0, 300], window_sec=86400, seed=42)


def test_observed_arrival_time_causality_and_equivalence(tmp_path: Path) -> None:
    csv_path = tmp_path / "events_with_arrival.csv"
    fieldnames, rows = _sample_tabular_rows(
        include_arrival=True, include_request_id=True, include_split=True
    )
    # Inject causal violation (arrival_time < timestamp), invalid label, and conflicting request metadata
    bad_ts = 1735689600 + 500
    rows.extend(
        [
            {
                "timestamp": bad_ts,
                "user_id": "U0",
                "item_id": "item_bad_lag",
                "label": 1,
                "request_id": "tr_bad_lag",
                "arrival_time": bad_ts - 10,
                "split": "train",
            },
            {
                "timestamp": bad_ts,
                "user_id": "U0",
                "item_id": "item_bad_lbl",
                "label": 2,
                "request_id": "tr_bad_lbl",
                "arrival_time": bad_ts + 10,
                "split": "train",
            },
            {
                "timestamp": bad_ts + 999,
                "user_id": "U_WRONG",
                "item_id": "item_conflict",
                "label": 1,
                "request_id": "tr_0",
                "arrival_time": bad_ts + 1005,
                "split": "train",
            },
        ]
    )
    _write_csv(csv_path, fieldnames, rows)

    ds = load_tabular_dataset(
        input_path=csv_path,
        dataset_name="my-search",
        delays_sec=[0, 300],
        window_sec=86400,
        seed=42,
    )

    assert ds.dataset_mode == "my-search"
    assert ds.observed_feedback_stream is not None
    assert ds.input_sources["arrival_time_mode"] == "observed"
    assert ds.input_sources["grouping_key"] == "request_id"
    assert ds.split_stats["train"]["anomalies"]["invalid_arrival_time_count"] == 1
    assert ds.split_stats["train"]["anomalies"]["invalid_label_count"] == 1
    assert ds.split_stats["train"]["anomalies"]["conflicting_request_metadata_count"] == 1

    # Verify exact incremental vs full equivalence under variable per-event arrival_time
    cfg = BenchmarkConfig(rounds=1, bootstrap_replicates=20, seed=42)
    specs = {s.config_id: s for s in build_experiment_specs(cfg)}
    for cadence in ("60min", "10min"):
        inc = run_quality_replay(ds, specs[f"{cadence}_inc"], cfg, check_invariants=True)
        full = run_quality_replay(ds, specs[f"{cadence}_full"], cfg, check_invariants=True)
        assert inc.final_state_sha256 == full.final_state_sha256
        assert inc.ranking_sha256 == full.ranking_sha256
        assert abs(inc.mean_ndcg10 - full.mean_ndcg10) == 0.0


def test_two_file_mode_and_validation_errors(tmp_path: Path) -> None:
    fieldnames, rows = _sample_tabular_rows(include_split=True)
    tr_rows = [{k: v for k, v in r.items() if k != "split"} for r in rows if r["split"] == "train"]
    dv_rows = [{k: v for k, v in r.items() if k != "split"} for r in rows if r["split"] == "dev"]
    cols = [c for c in fieldnames if c != "split"]

    tr_path = tmp_path / "train.csv"
    dv_path = tmp_path / "dev.csv"
    _write_csv(tr_path, cols, tr_rows)
    _write_csv(dv_path, cols, dv_rows)

    ds = load_tabular_dataset(
        train_path=tr_path,
        dev_path=dv_path,
        dataset_name="ads-pair",
        delays_sec=[0, 300],
        window_sec=86400,
        seed=42,
    )
    assert ds.dataset_mode == "ads-pair"
    assert ds.input_sources["split_mode"] == "explicit_files"
    assert ds.split_stats["train"]["request_count"] == 20
    assert ds.split_stats["dev"]["request_count"] == 12

    # Missing required column raises ValueError
    bad_path = tmp_path / "missing_col.csv"
    _write_csv(bad_path, ["timestamp", "user_id", "item_id"], [{"timestamp": 1, "user_id": "u", "item_id": "i"}])
    with pytest.raises(ValueError, match="Missing required column"):
        load_tabular_dataset(input_path=bad_path, delays_sec=[0, 300], window_sec=86400, seed=42)


def test_parquet_input_and_missing_pyarrow_message(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")

    fieldnames, rows = _sample_tabular_rows(include_arrival=True, include_split=True)
    # Normalize timestamps to int seconds and add an unreferenced extra column
    col_data: dict[str, list[object]] = {c: [] for c in fieldnames}
    col_data["extra_feature"] = []
    for r in rows:
        col_data["timestamp"].append(parse_generic_timestamp(r["timestamp"]))
        col_data["user_id"].append(str(r["user_id"]))
        col_data["item_id"].append(str(r["item_id"]))
        col_data["label"].append(int(r["label"]))
        col_data["arrival_time"].append(parse_generic_timestamp(r["arrival_time"]))
        col_data["split"].append(str(r["split"]))
        col_data["extra_feature"].append("ignored")

    pq_path = tmp_path / "logs.parquet"
    pq.write_table(pa.table(col_data), pq_path)

    ds = load_tabular_dataset(
        input_path=pq_path,
        delays_sec=[0, 300],
        window_sec=86400,
        seed=42,
    )
    assert ds.input_sources["input"]["source_kind"] == "parquet"
    assert ds.input_sources["arrival_time_mode"] == "observed"
    assert ds.split_stats["train"]["request_count"] == 20
    assert ds.split_stats["dev"]["request_count"] == 12

    # Simulate missing pyarrow
    real_import = builtins.__import__

    def _fake_import(name: str, *args: object, **kwargs: object) -> object:
        if name == "pyarrow" or name.startswith("pyarrow."):
            raise ImportError("No module named 'pyarrow'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _fake_import)
    with pytest.raises(ImportError, match=r"\[parquet\]"):
        load_tabular_dataset(input_path=pq_path, delays_sec=[0, 300], window_sec=86400, seed=42)


def test_cli_run_and_report_outside_repo_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Running `freshness run --input` from an external directory without configs/main.toml works end-to-end."""
    csv_path = tmp_path / "stream.csv"
    fieldnames, rows = _sample_tabular_rows(include_arrival=True, include_split=True)
    _write_csv(csv_path, fieldnames, rows)

    cfg_path = tmp_path / "fast.toml"
    cfg_path.write_text(
        "\n".join(
            [
                "[protocol]",
                "window_sec = 86400",
                "feedback_delay_sec = 300",
                "zero_delay_sec = 0",
                "seed = 42",
                "[benchmark]",
                "rounds = 1",
                "warmup_runs = 1",
                "min_measure_cpu_sec = 0.02",
                "max_repeat_count = 30",
                "num_threads = 1",
                "[evaluation]",
                "bootstrap_replicates = 20",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "res"
    fig_dir = tmp_path / "figs"

    # Run from tmp_path (no configs/main.toml present in cwd)
    monkeypatch.chdir(tmp_path)
    rc = cli_main(
        [
            "run",
            "--input",
            str(csv_path),
            "--dataset-name",
            "demo-csv",
            "--config",
            str(cfg_path),
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 0

    for fname in ("manifest.json", "quality.csv", "comparisons.csv", "runs.csv", "summary.csv"):
        assert (out_dir / fname).is_file()

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["dataset_mode"] == "demo-csv"
    assert manifest["input_sources"]["arrival_time_mode"] == "observed"
    for eq in manifest["equivalence_checks"].values():
        assert eq["state_identical"] is True
        assert eq["ranking_identical"] is True

    # Verify manifest does not leak username or Windows drive letters
    manifest_text = (out_dir / "manifest.json").read_text(encoding="utf-8")
    username = os.environ.get("USERNAME") or os.environ.get("USER")
    if username and len(username) >= 3:
        assert username.lower() not in manifest_text.lower()
    assert "C:\\" not in manifest_text

    # Generate figures from the saved custom-dataset results
    rc_rep = cli_main(["report", "--input", str(out_dir), "--out", str(fig_dir)])
    assert rc_rep == 0
    for fig_name in (
        "fig1_quality_vs_staleness.png",
        "fig2_cost_vs_quality.png",
        "fig3_incremental_vs_full.png",
    ):
        p = fig_dir / fig_name
        assert p.is_file() and p.stat().st_size > 10_000


def test_cli_run_without_config_flag_outside_repo_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Omitting --config outside the repo root falls back cleanly to built-in BenchmarkConfig defaults."""
    import freshness.cli as cli_mod

    csv_path = tmp_path / "minimal.csv"
    fieldnames, rows = _sample_tabular_rows()
    _write_csv(csv_path, fieldnames, rows)

    fast_default = BenchmarkConfig(
        rounds=1,
        warmup_runs=1,
        min_measure_cpu_sec=0.02,
        max_repeat_count=20,
        bootstrap_replicates=10,
    )
    monkeypatch.setattr(cli_mod, "load_config", lambda p=None: fast_default if p is None else cli_mod.load_config(p))
    monkeypatch.chdir(tmp_path)

    out_dir = tmp_path / "default_out"
    rc = cli_main(["run", "--input", str(csv_path), "--out", str(out_dir)])
    assert rc == 0
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["dataset_mode"] == "minimal"
    assert "--config" not in manifest["command"]

