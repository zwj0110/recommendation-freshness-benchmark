"""MIND-small behaviors.tsv loader, validation checks, and replay array preparation."""

from __future__ import annotations

import calendar
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import io
from pathlib import Path
from typing import Any, Iterable
import zipfile

import numpy as np

from freshness.envinfo import to_portable_relpath
from freshness.protocol import day_midnight
from freshness.scorer import make_tie_break_key
from freshness.state import FeedbackStream

MIND_TIME_FORMAT = "%m/%d/%Y %I:%M:%S %p"


@dataclass(frozen=True)
class ImpressionRecord:
    split: str
    impression_id: str
    user_id: str
    ts: int
    cand_news_ids: tuple[str, ...]
    cand_labels: tuple[int, ...]


@dataclass
class PreparedDataset:
    dataset_mode: str  # "MIND-small" | "SYNTHETIC"
    start_ts: int
    end_ts: int
    num_items: int
    num_dev_users: int
    total_dev_requests: int
    evaluated_dev_requests: int
    zero_click_dev_requests: int
    dev_alignment_sha256: str
    # Sorted dev request arrays (grouped by exact timestamp ascending)
    dev_ts: np.ndarray  # int64[N_dev]
    dev_req_offsets: np.ndarray  # int64[N_dev + 1]
    dev_cand_items: np.ndarray  # int32[K_dev]
    dev_cand_labels: np.ndarray  # int8[K_dev] (evaluator only, never passed to scorer)
    dev_tie_keys: np.ndarray  # uint64[K_dev]
    dev_user_idx: np.ndarray  # int32[N_dev]
    dev_second_ts: np.ndarray  # int64[S]
    dev_second_req_offsets: np.ndarray  # int64[S + 1]
    # Feedback streams keyed by delay_sec
    feedback_streams: dict[int, FeedbackStream]
    # Summary metadata for manifest.json (aggregate only; no raw rows or user lists)
    input_sources: dict[str, Any]
    split_stats: dict[str, Any]
    overlap_report: dict[str, Any]


@dataclass(frozen=True)
class WorkerBundle:
    """Compact array bundle passed to isolated benchmark subprocesses."""

    start_ts: int
    end_ts: int
    num_items: int
    total_dev_requests: int
    dev_req_offsets: np.ndarray
    dev_cand_items: np.ndarray
    dev_tie_keys: np.ndarray
    dev_second_ts: np.ndarray
    dev_second_req_offsets: np.ndarray
    fb_avail_ts: np.ndarray
    fb_offsets: np.ndarray
    fb_items: np.ndarray
    fb_clicks: np.ndarray

    def to_feedback_stream(self) -> FeedbackStream:
        return FeedbackStream(
            avail_ts=self.fb_avail_ts,
            offsets=self.fb_offsets,
            items=self.fb_items,
            clicks=self.fb_clicks,
            num_items=self.num_items,
        )


def parse_mind_timestamp(text: str) -> int:
    """Parse MIND log timestamp into UTC-naive epoch seconds independent of local timezone."""
    dt = datetime.strptime(text.strip(), MIND_TIME_FORMAT)
    return int(calendar.timegm(dt.timetuple()))


def format_utc_naive(ts: int) -> str:
    """Format UTC-naive epoch seconds as ISO-like calendar timestamp."""
    return datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def format_mind_timestamp(ts: int) -> str:
    """Format UTC-naive epoch seconds into MIND behaviors.tsv format."""
    dt = datetime.fromtimestamp(int(ts), tz=timezone.utc)
    return dt.strftime("%m/%d/%Y %I:%M:%S %p")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def resolve_split_source(data_dir: Path, split: str) -> tuple[Path, str]:
    """Locate either extracted `<split>/behaviors.tsv` or `MINDsmall_<split>.zip`."""
    extracted = data_dir / split / "behaviors.tsv"
    if extracted.is_file():
        return extracted, "tsv"
    archive = data_dir / f"MINDsmall_{split}.zip"
    if archive.is_file():
        return archive, "zip"
    raise FileNotFoundError(
        f"Missing MIND-small '{split}' split in '{data_dir.as_posix()}'. "
        f"Expected either '{extracted.as_posix()}' or '{archive.as_posix()}'. "
        "Download MINDsmall_train.zip and MINDsmall_dev.zip from https://msnews.github.io/ "
        "after reviewing and accepting the Microsoft Research License Terms."
    )


def _iter_behaviors_lines(path: Path, source_kind: str) -> Iterable[str]:
    if source_kind == "tsv":
        with path.open("r", encoding="utf-8") as f:
            yield from f
        return

    with zipfile.ZipFile(path, "r") as zf:
        matches = [
            name
            for name in zf.namelist()
            if name.endswith("behaviors.tsv") and not name.startswith("__MACOSX/")
        ]
        if not matches:
            raise ValueError(f"Archive '{path.name}' does not contain a behaviors.tsv entry.")
        matches.sort(key=len)
        with zf.open(matches[0], "r") as raw_stream:
            with io.TextIOWrapper(raw_stream, encoding="utf-8") as text_stream:
                yield from text_stream


def parse_behaviors_lines(
    lines: Iterable[str],
    split: str,
) -> tuple[list[ImpressionRecord], dict[str, Any]]:
    """Parse MIND behaviors.tsv lines with explicit anomaly accounting and zero silent drops."""
    records: list[ImpressionRecord] = []
    seen_imp_ids: set[str] = set()

    anomalies: dict[str, Any] = {
        "total_raw_lines": 0,
        "blank_lines_skipped": 0,
        "malformed_row_count": 0,
        "duplicate_request_key_count": 0,
        "invalid_candidate_token_count": 0,
        "empty_candidates_count": 0,
        "duplicate_candidate_in_impression_count": 0,
        "handling_rules": (
            "Malformed rows (wrong column count or invalid timestamp) are skipped; "
            "duplicate (split, impression_id) keys keep the first occurrence; "
            "candidate tokens lacking a valid 0/1 click label are skipped; "
            "rows with zero valid candidates are skipped; "
            "original candidate lists (including any duplicate candidate IDs) are preserved without negative sampling; "
            "history column is ignored for event generation because it lacks per-click timestamps."
        ),
    }

    for raw_line in lines:
        anomalies["total_raw_lines"] += 1
        line = raw_line.rstrip("\r\n")
        if not line:
            anomalies["blank_lines_skipped"] += 1
            continue

        parts = line.split("\t")
        if len(parts) != 5:
            anomalies["malformed_row_count"] += 1
            continue

        imp_id = parts[0].strip()
        user_id = parts[1].strip()
        time_str = parts[2].strip()
        impressions_str = parts[4].strip()

        if not imp_id or not user_id:
            anomalies["malformed_row_count"] += 1
            continue

        if imp_id in seen_imp_ids:
            anomalies["duplicate_request_key_count"] += 1
            continue

        try:
            ts = parse_mind_timestamp(time_str)
        except ValueError:
            anomalies["malformed_row_count"] += 1
            continue

        if not impressions_str:
            anomalies["empty_candidates_count"] += 1
            continue

        cand_ids: list[str] = []
        cand_labels: list[int] = []
        for token in impressions_str.split():
            sep = token.rfind("-")
            if sep <= 0 or sep == len(token) - 1:
                anomalies["invalid_candidate_token_count"] += 1
                continue
            news_id = token[:sep]
            label_str = token[sep + 1 :]
            if label_str not in ("0", "1"):
                anomalies["invalid_candidate_token_count"] += 1
                continue
            cand_ids.append(news_id)
            cand_labels.append(1 if label_str == "1" else 0)

        if not cand_ids:
            anomalies["empty_candidates_count"] += 1
            continue

        if len(set(cand_ids)) < len(cand_ids):
            anomalies["duplicate_candidate_in_impression_count"] += 1

        seen_imp_ids.add(imp_id)
        records.append(
            ImpressionRecord(
                split=split,
                impression_id=imp_id,
                user_id=user_id,
                ts=ts,
                cand_news_ids=tuple(cand_ids),
                cand_labels=tuple(cand_labels),
            )
        )

    if not records:
        raise ValueError(
            f"Split '{split}' produced 0 valid labeled impressions "
            f"(anomalies={anomalies}). Verify that behaviors.tsv includes click labels."
        )

    return records, anomalies


def compute_split_summary(records: list[ImpressionRecord], anomalies: dict[str, Any]) -> dict[str, Any]:
    timestamps = [r.ts for r in records]
    users = {r.user_id for r in records}
    unique_news: set[str] = set()
    total_candidates = 0
    total_clicks = 0
    zero_click = 0
    multi_click = 0
    hourly: Counter[str] = Counter()

    for r in records:
        total_candidates += len(r.cand_news_ids)
        unique_news.update(r.cand_news_ids)
        clicks = sum(r.cand_labels)
        total_clicks += clicks
        if clicks == 0:
            zero_click += 1
        elif clicks > 1:
            multi_click += 1
        hour_key = datetime.fromtimestamp(r.ts, tz=timezone.utc).strftime("%Y-%m-%d %H:00")
        hourly[hour_key] += 1

    return {
        "request_count": len(records),
        "unique_users": len(users),
        "total_candidates": total_candidates,
        "unique_news_ids": len(unique_news),
        "total_clicks": total_clicks,
        "zero_click_requests": zero_click,
        "multi_click_requests": multi_click,
        "avg_candidates_per_request": round(total_candidates / len(records), 4),
        "click_rate_per_candidate": round(total_clicks / total_candidates, 6),
        "start_time_utc_naive": format_utc_naive(min(timestamps)),
        "end_time_utc_naive": format_utc_naive(max(timestamps)),
        "start_ts": min(timestamps),
        "end_ts": max(timestamps),
        "hourly_request_counts": dict(sorted(hourly.items())),
        "anomalies": anomalies,
    }


def _build_feedback_stream(
    all_records: list[ImpressionRecord],
    item_to_idx: dict[str, int],
    delay_sec: int,
    start_ts: int,
    end_ts: int,
    window_sec: int,
) -> FeedbackStream:
    """Build sorted feedback array restricted to `[start_ts - window_sec, end_ts)`."""
    min_avail = start_ts - window_sec
    split_ord = {"train": 0, "dev": 1}
    eligible = [
        r for r in all_records if min_avail <= (r.ts + delay_sec) < end_ts
    ]
    eligible.sort(key=lambda r: (r.ts + delay_sec, r.ts, split_ord.get(r.split, 2), r.impression_id))

    m = len(eligible)
    avail_ts = np.empty(m, dtype=np.int64)
    offsets = np.empty(m + 1, dtype=np.int64)
    total_rows = sum(len(r.cand_news_ids) for r in eligible)
    items = np.empty(total_rows, dtype=np.int32)
    clicks = np.empty(total_rows, dtype=np.int8)

    cursor = 0
    offsets[0] = 0
    for idx, rec in enumerate(eligible):
        avail_ts[idx] = rec.ts + delay_sec
        k = len(rec.cand_news_ids)
        for j in range(k):
            items[cursor + j] = item_to_idx[rec.cand_news_ids[j]]
            clicks[cursor + j] = rec.cand_labels[j]
        cursor += k
        offsets[idx + 1] = cursor

    return FeedbackStream(
        avail_ts=avail_ts,
        offsets=offsets,
        items=items,
        clicks=clicks,
        num_items=len(item_to_idx),
    )


def prepare_dataset_from_records(
    train_records: list[ImpressionRecord],
    dev_records: list[ImpressionRecord],
    train_anomalies: dict[str, Any],
    dev_anomalies: dict[str, Any],
    *,
    dataset_mode: str,
    input_sources: dict[str, Any],
    delays_sec: Iterable[int],
    window_sec: int,
    seed: int,
    allow_train_dev_overlap: bool = False,
) -> PreparedDataset:
    """Validate splits, check temporal boundaries, and pack compact replay arrays."""
    if not dev_records:
        raise ValueError("dev split cannot be empty.")

    dev_sorted = sorted(dev_records, key=lambda r: (r.ts, r.impression_id))
    train_sorted = sorted(train_records, key=lambda r: (r.ts, r.impression_id))

    dev_min_ts = dev_sorted[0].ts
    end_ts = dev_sorted[-1].ts
    start_ts = day_midnight(dev_min_ts)

    # Check split date overlap and duplicate exact records
    train_max_ts = train_sorted[-1].ts if train_sorted else None
    train_ge_dev_min = sum(1 for r in train_sorted if r.ts >= dev_min_ts)
    train_ge_dev_midnight = sum(1 for r in train_sorted if r.ts >= start_ts)

    dev_sig_set = {(r.user_id, r.ts, r.cand_news_ids) for r in dev_sorted}
    exact_cross_split_dups = sum(
        1 for r in train_sorted if (r.user_id, r.ts, r.cand_news_ids) in dev_sig_set
    )
    train_imp_ids = {r.impression_id for r in train_sorted}
    dev_imp_ids = {r.impression_id for r in dev_sorted}
    shared_imp_id_count = len(train_imp_ids & dev_imp_ids)

    if train_ge_dev_min > 0 and not allow_train_dev_overlap:
        raise ValueError(
            f"Temporal overlap detected: {train_ge_dev_min} train impressions have timestamp >= "
            f"dev start ({format_utc_naive(dev_min_ts)}). Verify dataset files/splits before running."
        )

    # If overlap is explicitly allowed, deduplicate exact cross-split copies from train
    if exact_cross_split_dups > 0 and allow_train_dev_overlap:
        train_sorted = [
            r for r in train_sorted if (r.user_id, r.ts, r.cand_news_ids) not in dev_sig_set
        ]

    # Measure initial window coverage at start_ts for each delay
    unique_delays = sorted({int(d) for d in delays_sec})
    initial_coverage: dict[str, Any] = {}
    for d in unique_delays:
        in_init = [r for r in train_sorted if (start_ts - window_sec) <= (r.ts + d) < start_ts]
        trailing_into_dev = [r for r in train_sorted if start_ts <= (r.ts + d) < end_ts]
        if in_init:
            span_hours = round((max(r.ts for r in in_init) - min(r.ts for r in in_init)) / 3600.0, 2)
        else:
            span_hours = 0.0
        initial_coverage[f"delay_{d}s"] = {
            "train_requests_in_initial_window": len(in_init),
            "initial_window_span_hours": span_hours,
            "trailing_train_requests_arriving_in_dev": len(trailing_into_dev),
        }

    overlap_report: dict[str, Any] = {
        "train_max_time_utc_naive": format_utc_naive(train_max_ts) if train_max_ts is not None else None,
        "dev_start_midnight_utc_naive": format_utc_naive(start_ts),
        "dev_min_time_utc_naive": format_utc_naive(dev_min_ts),
        "dev_max_time_utc_naive": format_utc_naive(end_ts),
        "train_requests_at_or_after_dev_min": train_ge_dev_min,
        "train_requests_at_or_after_dev_midnight": train_ge_dev_midnight,
        "exact_cross_split_duplicate_records": exact_cross_split_dups,
        "shared_impression_id_strings_across_splits": shared_imp_id_count,
        "note_on_shared_imp_ids": (
            "Requests are keyed by (split, impression_id), so independent numeric IDs "
            "restarting per split in MIND do not collide."
        ),
        "initial_window_coverage": initial_coverage,
    }

    # Build deterministic integer vocabulary for news IDs across train + dev
    all_news: set[str] = set()
    for r in train_sorted:
        all_news.update(r.cand_news_ids)
    for r in dev_sorted:
        all_news.update(r.cand_news_ids)
    item_to_idx = {news_id: idx for idx, news_id in enumerate(sorted(all_news))}

    # Build deterministic integer mapping for dev users
    dev_users_sorted = sorted({r.user_id for r in dev_sorted})
    user_to_idx = {u: idx for idx, u in enumerate(dev_users_sorted)}

    n_dev = len(dev_sorted)
    total_dev_cands = sum(len(r.cand_news_ids) for r in dev_sorted)
    dev_ts = np.empty(n_dev, dtype=np.int64)
    dev_req_offsets = np.empty(n_dev + 1, dtype=np.int64)
    dev_cand_items = np.empty(total_dev_cands, dtype=np.int32)
    dev_cand_labels = np.empty(total_dev_cands, dtype=np.int8)
    dev_tie_keys = np.empty(total_dev_cands, dtype=np.uint64)
    dev_user_idx = np.empty(n_dev, dtype=np.int32)

    align_hash = hashlib.sha256()
    cursor = 0
    dev_req_offsets[0] = 0
    zero_click_dev = 0

    for i, rec in enumerate(dev_sorted):
        dev_ts[i] = rec.ts
        dev_user_idx[i] = user_to_idx[rec.user_id]
        k = len(rec.cand_news_ids)
        align_hash.update(f"{rec.split}|{rec.impression_id}|{rec.ts}|".encode("utf-8"))
        align_hash.update(",".join(rec.cand_news_ids).encode("utf-8"))
        align_hash.update(b"\n")

        seen_occ: Counter[str] = Counter()
        pos_in_req = 0
        for j in range(k):
            nid = rec.cand_news_ids[j]
            lbl = rec.cand_labels[j]
            occ = seen_occ[nid]
            seen_occ[nid] = occ + 1
            dev_cand_items[cursor + j] = item_to_idx[nid]
            dev_cand_labels[cursor + j] = lbl
            dev_tie_keys[cursor + j] = make_tie_break_key(
                seed=seed,
                split=rec.split,
                impression_id=rec.impression_id,
                news_id=nid,
                occ_idx=occ,
            )
            pos_in_req += lbl
        if pos_in_req == 0:
            zero_click_dev += 1
        cursor += k
        dev_req_offsets[i + 1] = cursor

    # Group dev requests by distinct timestamp second
    distinct_seconds: list[int] = []
    sec_offsets: list[int] = [0]
    i = 0
    while i < n_dev:
        cur_t = int(dev_ts[i])
        distinct_seconds.append(cur_t)
        j = i + 1
        while j < n_dev and int(dev_ts[j]) == cur_t:
            j += 1
        sec_offsets.append(j)
        i = j

    dev_second_ts = np.asarray(distinct_seconds, dtype=np.int64)
    dev_second_req_offsets = np.asarray(sec_offsets, dtype=np.int64)

    all_records = train_sorted + dev_sorted
    feedback_streams = {
        d: _build_feedback_stream(
            all_records=all_records,
            item_to_idx=item_to_idx,
            delay_sec=d,
            start_ts=start_ts,
            end_ts=end_ts,
            window_sec=window_sec,
        )
        for d in unique_delays
    }

    split_stats = {
        "train": compute_split_summary(train_sorted, train_anomalies) if train_sorted else {"request_count": 0},
        "dev": compute_split_summary(dev_sorted, dev_anomalies),
    }

    return PreparedDataset(
        dataset_mode=dataset_mode,
        start_ts=start_ts,
        end_ts=end_ts,
        num_items=len(item_to_idx),
        num_dev_users=len(dev_users_sorted),
        total_dev_requests=n_dev,
        evaluated_dev_requests=n_dev - zero_click_dev,
        zero_click_dev_requests=zero_click_dev,
        dev_alignment_sha256=align_hash.hexdigest(),
        dev_ts=dev_ts,
        dev_req_offsets=dev_req_offsets,
        dev_cand_items=dev_cand_items,
        dev_cand_labels=dev_cand_labels,
        dev_tie_keys=dev_tie_keys,
        dev_user_idx=dev_user_idx,
        dev_second_ts=dev_second_ts,
        dev_second_req_offsets=dev_second_req_offsets,
        feedback_streams=feedback_streams,
        input_sources=input_sources,
        split_stats=split_stats,
        overlap_report=overlap_report,
    )


def load_mind_small_dataset(
    data_dir: Path,
    *,
    delays_sec: Iterable[int],
    window_sec: int,
    seed: int,
    allow_train_dev_overlap: bool = False,
    base_dir: Path | None = None,
) -> PreparedDataset:
    """Load MIND-small train and dev splits from local zips or extracted behaviors.tsv files."""
    train_path, train_kind = resolve_split_source(data_dir, "train")
    dev_path, dev_kind = resolve_split_source(data_dir, "dev")

    train_records, train_anomalies = parse_behaviors_lines(
        _iter_behaviors_lines(train_path, train_kind),
        split="train",
    )
    dev_records, dev_anomalies = parse_behaviors_lines(
        _iter_behaviors_lines(dev_path, dev_kind),
        split="dev",
    )

    input_sources = {
        "train": {
            "relative_path": to_portable_relpath(train_path, base_dir=base_dir),
            "source_kind": train_kind,
            "size_bytes": train_path.stat().st_size,
            "sha256": sha256_file(train_path),
        },
        "dev": {
            "relative_path": to_portable_relpath(dev_path, base_dir=base_dir),
            "source_kind": dev_kind,
            "size_bytes": dev_path.stat().st_size,
            "sha256": sha256_file(dev_path),
        },
    }

    return prepare_dataset_from_records(
        train_records=train_records,
        dev_records=dev_records,
        train_anomalies=train_anomalies,
        dev_anomalies=dev_anomalies,
        dataset_mode="MIND-small",
        input_sources=input_sources,
        delays_sec=delays_sec,
        window_sec=window_sec,
        seed=seed,
        allow_train_dev_overlap=allow_train_dev_overlap,
    )


def save_worker_bundle(path: Path, dataset: PreparedDataset, delay_sec: int) -> None:
    stream = dataset.feedback_streams[delay_sec]
    np.savez(
        path,
        meta=np.asarray(
            [dataset.start_ts, dataset.end_ts, dataset.num_items, dataset.total_dev_requests],
            dtype=np.int64,
        ),
        dev_req_offsets=dataset.dev_req_offsets,
        dev_cand_items=dataset.dev_cand_items,
        dev_tie_keys=dataset.dev_tie_keys,
        dev_second_ts=dataset.dev_second_ts,
        dev_second_req_offsets=dataset.dev_second_req_offsets,
        fb_avail_ts=stream.avail_ts,
        fb_offsets=stream.offsets,
        fb_items=stream.items,
        fb_clicks=stream.clicks,
    )


def load_worker_bundle(path: Path) -> WorkerBundle:
    with np.load(path, allow_pickle=False) as data:
        meta = data["meta"]
        return WorkerBundle(
            start_ts=int(meta[0]),
            end_ts=int(meta[1]),
            num_items=int(meta[2]),
            total_dev_requests=int(meta[3]),
            dev_req_offsets=data["dev_req_offsets"],
            dev_cand_items=data["dev_cand_items"],
            dev_tie_keys=data["dev_tie_keys"],
            dev_second_ts=data["dev_second_ts"],
            dev_second_req_offsets=data["dev_second_req_offsets"],
            fb_avail_ts=data["fb_avail_ts"],
            fb_offsets=data["fb_offsets"],
            fb_items=data["fb_items"],
            fb_clicks=data["fb_clicks"],
        )
