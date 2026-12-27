"""Exact integer window-state implementations: incremental maintenance and full recomputation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FeedbackStream:
    """Pre-sorted feedback candidate stream indexed by availability timestamp `a = s + D`."""

    avail_ts: np.ndarray  # int64[M], non-decreasing
    offsets: np.ndarray  # int64[M + 1], CSR offsets into items/clicks
    items: np.ndarray  # int32[K]
    clicks: np.ndarray  # int8[K], 0 or 1
    num_items: int


@dataclass
class WorkloadStats:
    refresh_count: int = 0
    init_rows_processed: int = 0
    added_rows_processed: int = 0
    expired_rows_processed: int = 0
    rescanned_rows_processed: int = 0

    @property
    def total_rows_processed(self) -> int:
        return (
            self.init_rows_processed
            + self.added_rows_processed
            + self.expired_rows_processed
            + self.rescanned_rows_processed
        )


def _bincount_counts(
    items: np.ndarray,
    clicks: np.ndarray,
    num_items: int,
) -> tuple[np.ndarray, np.ndarray]:
    if items.size == 0:
        return (
            np.zeros(num_items, dtype=np.int64),
            np.zeros(num_items, dtype=np.int64),
        )
    n = np.bincount(items, minlength=num_items).astype(np.int64, copy=False)
    clicked_items = items[clicks != 0]
    if clicked_items.size == 0:
        c = np.zeros(num_items, dtype=np.int64)
    else:
        c = np.bincount(clicked_items, minlength=num_items).astype(np.int64, copy=False)
    return n, c


def _apply_delta(
    n: np.ndarray,
    c: np.ndarray,
    items: np.ndarray,
    clicks: np.ndarray,
    sign: int,
    num_items: int,
    bincount_threshold: int,
) -> None:
    if items.size == 0:
        return
    if items.size >= bincount_threshold:
        dn, dc = _bincount_counts(items, clicks, num_items)
        if sign > 0:
            n += dn
            c += dc
        else:
            n -= dn
            c -= dc
        return

    clicked_items = items[clicks != 0]
    if sign > 0:
        np.add.at(n, items, 1)
        if clicked_items.size > 0:
            np.add.at(c, clicked_items, 1)
    else:
        np.subtract.at(n, items, 1)
        if clicked_items.size > 0:
            np.subtract.at(c, clicked_items, 1)


class IncrementalState:
    """Exact rolling-window state updated incrementally with two sorted pointers."""

    def __init__(self, stream: FeedbackStream, window_sec: int) -> None:
        self.stream = stream
        self.window_sec = int(window_sec)
        self.num_items = stream.num_items
        self._bincount_threshold = max(4096, self.num_items // 2)
        self.n = np.zeros(self.num_items, dtype=np.int64)
        self.c = np.zeros(self.num_items, dtype=np.int64)
        self.lo = 0
        self.hi = 0
        self.boundary = 0
        self.stats = WorkloadStats()

    def init(self, start_ts: int) -> None:
        avail_ts = self.stream.avail_ts
        offsets = self.stream.offsets
        self.boundary = int(start_ts)
        self.lo = int(np.searchsorted(avail_ts, self.boundary - self.window_sec, side="left"))
        self.hi = int(np.searchsorted(avail_ts, self.boundary, side="left"))
        row_lo = int(offsets[self.lo])
        row_hi = int(offsets[self.hi])
        self.stats.init_rows_processed = row_hi - row_lo
        if row_hi > row_lo:
            self.n, self.c = _bincount_counts(
                self.stream.items[row_lo:row_hi],
                self.stream.clicks[row_lo:row_hi],
                self.num_items,
            )
        else:
            self.n = np.zeros(self.num_items, dtype=np.int64)
            self.c = np.zeros(self.num_items, dtype=np.int64)

    def advance(self, boundary: int) -> None:
        b = int(boundary)
        if b < self.boundary:
            raise ValueError(f"Non-monotonic boundary advance: {b} < {self.boundary}")
        self.boundary = b
        self.stats.refresh_count += 1

        avail_ts = self.stream.avail_ts
        offsets = self.stream.offsets
        m = avail_ts.size

        old_hi = self.hi
        if old_hi < m and avail_ts[old_hi] < b:
            new_hi = old_hi + int(np.searchsorted(avail_ts[old_hi:], b, side="left"))
        else:
            new_hi = old_hi

        exp_cutoff = b - self.window_sec
        old_lo = self.lo
        if old_lo < new_hi and avail_ts[old_lo] < exp_cutoff:
            new_lo = old_lo + int(np.searchsorted(avail_ts[old_lo:new_hi], exp_cutoff, side="left"))
        else:
            new_lo = old_lo

        if new_lo == old_lo and new_hi == old_hi:
            return

        exp_end = old_hi if new_lo > old_hi else new_lo
        if exp_end > old_lo:
            r0 = int(offsets[old_lo])
            r1 = int(offsets[exp_end])
            self.stats.expired_rows_processed += r1 - r0
            _apply_delta(
                self.n,
                self.c,
                self.stream.items[r0:r1],
                self.stream.clicks[r0:r1],
                sign=-1,
                num_items=self.num_items,
                bincount_threshold=self._bincount_threshold,
            )

        add_start = new_lo if new_lo > old_hi else old_hi
        if new_hi > add_start:
            r0 = int(offsets[add_start])
            r1 = int(offsets[new_hi])
            self.stats.added_rows_processed += r1 - r0
            _apply_delta(
                self.n,
                self.c,
                self.stream.items[r0:r1],
                self.stream.clicks[r0:r1],
                sign=+1,
                num_items=self.num_items,
                bincount_threshold=self._bincount_threshold,
            )

        self.lo = new_lo
        self.hi = new_hi


class FullRecomputeState:
    """Reference rolling-window state recomputed from the time-indexed window at every boundary."""

    def __init__(self, stream: FeedbackStream, window_sec: int) -> None:
        self.stream = stream
        self.window_sec = int(window_sec)
        self.num_items = stream.num_items
        self.n = np.zeros(self.num_items, dtype=np.int64)
        self.c = np.zeros(self.num_items, dtype=np.int64)
        self.boundary = 0
        self.stats = WorkloadStats()

    def _recompute_window(self, b: int) -> int:
        avail_ts = self.stream.avail_ts
        offsets = self.stream.offsets
        lo = int(np.searchsorted(avail_ts, b - self.window_sec, side="left"))
        hi = int(np.searchsorted(avail_ts, b, side="left"))
        row_lo = int(offsets[lo])
        row_hi = int(offsets[hi])
        self.n, self.c = _bincount_counts(
            self.stream.items[row_lo:row_hi],
            self.stream.clicks[row_lo:row_hi],
            self.num_items,
        )
        return row_hi - row_lo

    def init(self, start_ts: int) -> None:
        self.boundary = int(start_ts)
        self.stats.init_rows_processed = self._recompute_window(self.boundary)

    def advance(self, boundary: int) -> None:
        b = int(boundary)
        if b < self.boundary:
            raise ValueError(f"Non-monotonic boundary advance: {b} < {self.boundary}")
        self.boundary = b
        self.stats.refresh_count += 1
        self.stats.rescanned_rows_processed += self._recompute_window(b)


def create_state(
    implementation: str,
    stream: FeedbackStream,
    window_sec: int,
) -> IncrementalState | FullRecomputeState:
    if implementation == "incremental":
        return IncrementalState(stream=stream, window_sec=window_sec)
    if implementation == "full":
        return FullRecomputeState(stream=stream, window_sec=window_sec)
    raise ValueError(f"Unknown state implementation '{implementation}'.")


def assert_count_invariants(n: np.ndarray, c: np.ndarray) -> None:
    if np.any(c < 0) or np.any(n < c):
        raise AssertionError("Count invariant violated: expected 0 <= c <= n for all items.")
