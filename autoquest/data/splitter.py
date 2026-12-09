"""Strict episode-level train/val splitter with zero leakage verification."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np


def split_episodes(
    episode_ids: Sequence[str],
    val_ratio: float = 0.10,
    seed: int = 42,
) -> tuple[list[str], list[str]]:
    """Split unique episode IDs into disjoint train and validation episode lists."""
    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")

    unique_ids = sorted(set(episode_ids))
    if len(unique_ids) < 2:
        raise ValueError(f"Need at least 2 unique episodes to split, got {len(unique_ids)}")

    rng = np.random.default_rng(seed)
    shuffled = list(unique_ids)
    rng.shuffle(shuffled)

    val_count = max(1, int(math.ceil(len(shuffled) * val_ratio)))
    if val_count >= len(shuffled):
        val_count = len(shuffled) - 1

    val_ids = sorted(shuffled[:val_count])
    train_ids = sorted(shuffled[val_count:])

    train_set = set(train_ids)
    val_set = set(val_ids)
    overlap = train_set.intersection(val_set)
    assert not overlap, f"Episode leakage detected between train and val: {overlap}"
    return train_ids, val_ids


def verify_no_leakage(
    train_records: Sequence[dict[str, Any]],
    val_records: Sequence[dict[str, Any]],
) -> None:
    """Assert that train and validation records share zero episode IDs."""
    train_episodes = {str(r["episode_id"]) for r in train_records}
    val_episodes = {str(r["episode_id"]) for r in val_records}
    overlap = train_episodes.intersection(val_episodes)
    assert not overlap, f"Zero-overlap assertion failed! Shared episode_ids: {sorted(overlap)}"


def split_dataset_records(
    records: Sequence[dict[str, Any]],
    val_ratio: float = 0.10,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str], list[str]]:
    """Partition trajectory frame records strictly by `episode_id`."""
    if not records:
        raise ValueError("Cannot split an empty records sequence")

    episode_ids = [str(r["episode_id"]) for r in records]
    train_ids, val_ids = split_episodes(episode_ids, val_ratio=val_ratio, seed=seed)
    val_set = set(val_ids)

    train_records: list[dict[str, Any]] = []
    val_records: list[dict[str, Any]] = []
    for rec in records:
        if str(rec["episode_id"]) in val_set:
            val_records.append(rec)
        else:
            train_records.append(rec)

    verify_no_leakage(train_records, val_records)
    return train_records, val_records, train_ids, val_ids
