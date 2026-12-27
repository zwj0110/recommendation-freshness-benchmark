"""Tests for MIND behaviors.tsv parsing, zip reading, anomaly accounting, and overlap checks."""

from __future__ import annotations

from pathlib import Path
import zipfile

import pytest

from freshness.data import (
    load_mind_small_dataset,
    parse_behaviors_lines,
    parse_mind_timestamp,
)


def test_parse_mind_timestamp_timezone_independent() -> None:
    t1 = parse_mind_timestamp("11/15/2019 12:00:00 AM")
    t2 = parse_mind_timestamp("11/15/2019 12:00:00 PM")
    t3 = parse_mind_timestamp("11/15/2019 11:59:59 PM")
    assert t2 - t1 == 43200
    assert t3 - t1 == 86399
    assert t1 % 86400 == 0


def test_parse_behaviors_anomalies_accounted_explicitly() -> None:
    lines = [
        "1\tU1\t11/15/2019 10:00:00 AM\tN99 N100\tN1-1 N2-0\n",
        "1\tU1\t11/15/2019 10:00:01 AM\t\tN1-0 N2-1\n",  # duplicate impression_id
        "bad_row_missing_tabs\n",  # malformed
        "2\tU2\tNOT_A_DATE\t\tN1-1\n",  # bad timestamp
        "3\tU3\t11/15/2019 10:01:00 AM\t\t\n",  # empty candidates
        "4\tU4\t11/15/2019 10:02:00 AM\t\tN1-1 N_BAD N2-2 N3-0 N1-0\n",  # invalid tokens + dup candidate
    ]
    records, anomalies = parse_behaviors_lines(lines, split="dev")
    assert len(records) == 2
    assert anomalies["duplicate_request_key_count"] == 1
    assert anomalies["malformed_row_count"] == 2
    assert anomalies["empty_candidates_count"] == 1
    assert anomalies["invalid_candidate_token_count"] == 2
    assert anomalies["duplicate_candidate_in_impression_count"] == 1
    # Original valid candidates preserved without negative sampling
    assert records[1].cand_news_ids == ("N1", "N3", "N1")
    assert records[1].cand_labels == (1, 0, 0)


def test_load_from_zip_and_reject_train_dev_overlap(tmp_path: Path) -> None:
    train_tsv = (
        "1\tU1\t11/14/2019 11:00:00 PM\t\tN1-1 N2-0\n"
        "2\tU2\t11/14/2019 11:58:00 PM\t\tN1-0 N2-1\n"
    )
    dev_tsv = (
        "1\tU3\t11/15/2019 12:15:00 AM\t\tN1-1 N2-0\n"
        "2\tU4\t11/15/2019 01:15:00 AM\t\tN1-0 N2-1\n"
    )
    with zipfile.ZipFile(tmp_path / "MINDsmall_train.zip", "w") as zf:
        zf.writestr("behaviors.tsv", train_tsv)
    with zipfile.ZipFile(tmp_path / "MINDsmall_dev.zip", "w") as zf:
        zf.writestr("behaviors.tsv", dev_tsv)

    ds = load_mind_small_dataset(tmp_path, delays_sec=(0, 300), window_sec=86400, seed=42, base_dir=tmp_path)
    assert ds.dataset_mode == "MIND-small"
    assert ds.total_dev_requests == 2
    assert ds.overlap_report["shared_impression_id_strings_across_splits"] == 2
    assert ds.overlap_report["initial_window_coverage"]["delay_300s"]["trailing_train_requests_arriving_in_dev"] == 1

    # Now create temporal overlap (train timestamp after dev start) and confirm strict error
    overlap_dir = tmp_path / "overlap"
    (overlap_dir / "train").mkdir(parents=True)
    (overlap_dir / "dev").mkdir(parents=True)
    (overlap_dir / "train" / "behaviors.tsv").write_text(
        "1\tU1\t11/15/2019 02:00:00 AM\t\tN1-1 N2-0\n", encoding="utf-8"
    )
    (overlap_dir / "dev" / "behaviors.tsv").write_text(dev_tsv, encoding="utf-8")

    with pytest.raises(ValueError, match="Temporal overlap detected"):
        load_mind_small_dataset(overlap_dir, delays_sec=(300,), window_sec=86400, seed=42, base_dir=overlap_dir)
