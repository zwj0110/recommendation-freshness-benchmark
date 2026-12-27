"""Original deterministic synthetic dataset generator and Section 5 acceptance fixture."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from freshness.data import (
    ImpressionRecord,
    PreparedDataset,
    parse_mind_timestamp,
    prepare_dataset_from_records,
)


def build_acceptance_example_records() -> list[ImpressionRecord]:
    """Build the exact 5-row acceptance test from Section 5 of the benchmark spec."""
    rows = [
        ("1", "U1", "11/15/2019 09:54:59 AM", ("A", "B"), (1, 0)),
        ("2", "U2", "11/15/2019 09:55:00 AM", ("A", "B"), (0, 1)),
        ("3", "U3", "11/15/2019 10:04:59 AM", ("A", "B"), (0, 1)),
        ("4", "U4", "11/15/2019 10:05:00 AM", ("A", "B"), (1, 0)),
        ("5", "U5", "11/15/2019 10:17:00 AM", ("A", "B"), (0, 1)),
    ]
    return [
        ImpressionRecord(
            split="dev",
            impression_id=imp_id,
            user_id=uid,
            ts=parse_mind_timestamp(ts_str),
            cand_news_ids=cands,
            cand_labels=labels,
        )
        for imp_id, uid, ts_str, cands, labels in rows
    ]


def generate_synthetic_dataset(
    *,
    delays_sec: list[int] | tuple[int, ...] = (0, 300),
    window_sec: int = 86400,
    seed: int = 42,
    n_train: int = 3600,
    n_dev: int = 2400,
    n_users: int = 450,
    n_evergreen: int = 120,
    n_burst_articles: int = 480,
) -> PreparedDataset:
    """Generate a reproducible 2-day synthetic news impression log (train=day1, dev=day2).

    Models fast-moving breaking-news popularity bursts (peaking quickly and decaying over ~40-90 min)
    alongside slower evergreen articles, cold-start arrivals, multi-click impressions, a small
    fraction of zero-click impressions, and trailing train events within 5 minutes of midnight.
    """
    rng = np.random.default_rng(seed)

    day1_start = parse_mind_timestamp("01/01/2025 12:00:00 AM")
    day2_start = day1_start + 86400
    day2_end = day2_start + 86399

    total_articles = n_evergreen + n_burst_articles
    news_ids = [f"SN{i:05d}" for i in range(total_articles)]
    user_ids = [f"SU{i:04d}" for i in range(n_users)]

    # Evergreen items: available all 48h with modest stable CTR
    publish_ts = np.empty(total_articles, dtype=np.int64)
    peak_ctr = np.empty(total_articles, dtype=np.float64)
    decay_tau = np.empty(total_articles, dtype=np.float64)
    base_ctr = np.empty(total_articles, dtype=np.float64)

    publish_ts[:n_evergreen] = day1_start - 3600
    base_ctr[:n_evergreen] = rng.uniform(0.015, 0.055, size=n_evergreen)
    peak_ctr[:n_evergreen] = 0.0
    decay_tau[:n_evergreen] = 86400.0

    # Burst items: published across the 48h span; some are viral breaking stories (high CTR)
    # and some are low-CTR decoys, creating a genuine freshness signal over 10-60 minute windows.
    burst_pub = np.sort(rng.integers(day1_start, day2_end - 600, size=n_burst_articles))
    publish_ts[n_evergreen:] = burst_pub
    is_viral = rng.random(n_burst_articles) < 0.28
    base_ctr[n_evergreen:] = rng.uniform(0.008, 0.025, size=n_burst_articles)
    peak_ctr[n_evergreen:] = np.where(
        is_viral,
        rng.uniform(0.18, 0.36, size=n_burst_articles),
        rng.uniform(0.005, 0.03, size=n_burst_articles),
    )
    decay_tau[n_evergreen:] = np.where(
        is_viral,
        rng.uniform(1800.0, 4200.0, size=n_burst_articles),  # 30-70 min half-life scale
        rng.uniform(1200.0, 3600.0, size=n_burst_articles),
    )

    def _sample_timestamps(start: int, count: int, ensure_trailing: bool) -> np.ndarray:
        # Diurnal traffic wave with daytime peak and quiet overnight hours
        hour_weights = np.array(
            [
                0.35, 0.25, 0.20, 0.18, 0.22, 0.35,
                0.65, 1.00, 1.30, 1.45, 1.50, 1.45,
                1.40, 1.35, 1.30, 1.35, 1.45, 1.55,
                1.45, 1.30, 1.10, 0.90, 0.70, 0.50,
            ],
            dtype=np.float64,
        )
        hour_probs = hour_weights / hour_weights.sum()
        hours = rng.choice(24, size=count, p=hour_probs)
        secs_in_hour = rng.integers(0, 3600, size=count)
        ts_arr = start + hours * 3600 + secs_in_hour
        if ensure_trailing and count >= 20:
            # Guarantee trailing train events in the final 5 minutes before midnight
            ts_arr[:15] = start + 86400 - rng.integers(1, 295, size=15)
        # Introduce occasional exact same-second requests
        if count >= 40:
            ts_arr[20:30] = ts_arr[19]
        ts_arr.sort()
        return ts_arr

    def _true_ctr(item_indices: np.ndarray, t: int) -> np.ndarray:
        age = np.maximum(0.0, (t - publish_ts[item_indices]).astype(np.float64))
        ctr = base_ctr[item_indices] + peak_ctr[item_indices] * np.exp(-age / decay_tau[item_indices])
        return np.clip(ctr, 0.005, 0.65)

    def _make_split(split: str, ts_arr: np.ndarray) -> list[ImpressionRecord]:
        records: list[ImpressionRecord] = []
        # Zipf-like user activity distribution
        ranks = np.arange(1, n_users + 1, dtype=np.float64)
        user_probs = (1.0 / np.power(ranks, 0.75))
        user_probs /= user_probs.sum()
        sampled_users = rng.choice(n_users, size=ts_arr.size, p=user_probs)

        for idx, (t_val, u_idx) in enumerate(zip(ts_arr, sampled_users), start=1):
            t = int(t_val)
            # Active burst items published within last 3 hours
            recent_mask = (publish_ts >= t - 10800) & (publish_ts <= t)
            recent_pool = np.flatnonzero(recent_mask)
            n_cand = int(rng.integers(14, 34))

            chosen: list[int] = []
            if recent_pool.size > 0:
                take_recent = min(int(math.ceil(n_cand * 0.65)), int(recent_pool.size))
                chosen.extend(rng.choice(recent_pool, size=take_recent, replace=False).tolist())
            remaining = n_cand - len(chosen)
            if remaining > 0:
                evergreen_pool = np.arange(n_evergreen)
                chosen.extend(
                    rng.choice(evergreen_pool, size=min(remaining, n_evergreen), replace=False).tolist()
                )
            cand_arr = np.asarray(chosen, dtype=np.int64)
            rng.shuffle(cand_arr)

            probs = _true_ctr(cand_arr, t)
            # Small realistic fraction (~1.5%) of zero-click impressions; otherwise at least 1 click
            if rng.random() < 0.015:
                labels = np.zeros(cand_arr.size, dtype=np.int8)
            else:
                labels = (rng.random(cand_arr.size) < probs).astype(np.int8)
                if labels.sum() == 0:
                    # Force 1 click proportional to true CTR
                    pick = int(rng.choice(cand_arr.size, p=probs / probs.sum()))
                    labels[pick] = 1

            records.append(
                ImpressionRecord(
                    split=split,
                    impression_id=str(idx),
                    user_id=user_ids[int(u_idx)],
                    ts=t,
                    cand_news_ids=tuple(news_ids[i] for i in cand_arr.tolist()),
                    cand_labels=tuple(int(x) for x in labels.tolist()),
                )
            )
        return records

    train_ts = _sample_timestamps(day1_start, n_train, ensure_trailing=True)
    dev_ts = _sample_timestamps(day2_start, n_dev, ensure_trailing=False)

    train_records = _make_split("train", train_ts)
    dev_records = _make_split("dev", dev_ts)

    empty_anomalies: dict[str, Any] = {
        "total_raw_lines": 0,
        "blank_lines_skipped": 0,
        "malformed_row_count": 0,
        "duplicate_request_key_count": 0,
        "invalid_candidate_token_count": 0,
        "empty_candidates_count": 0,
        "duplicate_candidate_in_impression_count": 0,
        "handling_rules": "Synthetic generator produces clean labeled records directly.",
    }
    train_anom = {**empty_anomalies, "total_raw_lines": len(train_records)}
    dev_anom = {**empty_anomalies, "total_raw_lines": len(dev_records)}

    input_sources = {
        "mode": "SYNTHETIC",
        "warning": (
            "SYNTHETIC DEMO DATA ONLY. Generated offline to validate pipeline correctness, "
            "timing harness, bootstrap, and plotting. Not real MIND-small results."
        ),
        "generator_params": {
            "seed": seed,
            "n_train": n_train,
            "n_dev": n_dev,
            "n_users": n_users,
            "n_evergreen": n_evergreen,
            "n_burst_articles": n_burst_articles,
        },
    }

    return prepare_dataset_from_records(
        train_records=train_records,
        dev_records=dev_records,
        train_anomalies=train_anom,
        dev_anomalies=dev_anom,
        dataset_mode="SYNTHETIC",
        input_sources=input_sources,
        delays_sec=delays_sec,
        window_sec=window_sec,
        seed=seed,
        allow_train_dev_overlap=False,
    )
