"""Read-only smoothed CTR scoring and deterministic label-free tie-breaking."""

from __future__ import annotations

import hashlib

import numpy as np


def make_tie_break_key(
    seed: int,
    split: str,
    impression_id: str,
    news_id: str,
    occ_idx: int = 0,
) -> int:
    """Return a deterministic unsigned 64-bit tie-break key independent of labels and hash seed."""
    payload = f"{seed}|{split}|{impression_id}|{news_id}|{occ_idx}".encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, byteorder="big", signed=False)


def score_candidates(
    cand_items: np.ndarray,
    n: np.ndarray,
    c: np.ndarray,
    prior_alpha: float,
    prior_weight: float,
) -> np.ndarray:
    """Compute smoothed CTR scores `(c + prior_alpha) / (n + prior_weight)` for candidate items."""
    return (c[cand_items] + prior_alpha) / (n[cand_items] + prior_weight)


def rank_candidates(
    cand_items: np.ndarray,
    tie_keys: np.ndarray,
    n: np.ndarray,
    c: np.ndarray,
    prior_alpha: float,
    prior_weight: float,
) -> np.ndarray:
    """Return candidate permutation indices sorted by descending score, then ascending tie_key.

    Read-only with respect to `n` and `c`; labels are intentionally excluded from the signature.
    """
    scores = (c[cand_items] + prior_alpha) / (n[cand_items] + prior_weight)
    return np.lexsort((tie_keys, -scores))
