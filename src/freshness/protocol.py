"""Time-alignment and refresh-boundary protocol definitions."""

from __future__ import annotations

import numpy as np

SECONDS_PER_DAY = 86400


def day_midnight(ts: int) -> int:
    """Return 00:00:00 UTC-naive calendar timestamp for the log day containing `ts`."""
    return (int(ts) // SECONDS_PER_DAY) * SECONDS_PER_DAY


def snapshot_boundary(t: int, period_sec: int | None) -> int:
    """Return snapshot boundary `b` for a request at timestamp `t`.

    - Periodic schedule: most recent log-day-midnight-aligned refresh boundary `<= t`.
    - Event-driven schedule (`period_sec is None`): `b = t`.
    """
    t_int = int(t)
    if period_sec is None:
        return t_int
    if period_sec <= 0:
        raise ValueError("period_sec must be positive or None.")
    d0 = day_midnight(t_int)
    return d0 + ((t_int - d0) // period_sec) * period_sec


def build_periodic_boundaries(start_ts: int, end_ts: int, period_sec: int) -> np.ndarray:
    """Return all periodic refresh boundaries strictly after `start_ts` up to `snapshot_boundary(end_ts, period_sec)`.

    Includes empty intervals that contain no dev requests, matching the protocol rule that
    periodic schedules execute every scheduled refresh through the last dev request boundary.
    """
    if period_sec <= 0:
        raise ValueError("period_sec must be positive.")
    last_b = snapshot_boundary(end_ts, period_sec)
    if last_b <= start_ts:
        return np.empty(0, dtype=np.int64)

    boundaries: list[int] = []
    cur_day = day_midnight(start_ts)
    last_day = day_midnight(last_b)
    while cur_day <= last_day:
        offset = 0
        while offset < SECONDS_PER_DAY:
            b = cur_day + offset
            if start_ts < b <= last_b:
                boundaries.append(b)
            offset += period_sec
        cur_day += SECONDS_PER_DAY
    return np.asarray(boundaries, dtype=np.int64)


def build_event_driven_boundaries(start_ts: int, dev_second_ts: np.ndarray) -> np.ndarray:
    """Return distinct request seconds strictly after `start_ts` for event-driven advancement."""
    if dev_second_ts.size == 0:
        return np.empty(0, dtype=np.int64)
    return dev_second_ts[dev_second_ts > start_ts].astype(np.int64, copy=False)


def build_schedule_boundaries(
    start_ts: int,
    end_ts: int,
    dev_second_ts: np.ndarray,
    period_sec: int | None,
) -> np.ndarray:
    """Return ordered post-init refresh boundaries for either periodic or event-driven mode."""
    if period_sec is None:
        return build_event_driven_boundaries(start_ts, dev_second_ts)
    return build_periodic_boundaries(start_ts, end_ts, period_sec)
