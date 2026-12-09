"""Tests for strict episode-level train/val splitting and leakage prevention."""

from __future__ import annotations

import numpy as np
import pytest

from autoquest.data.splitter import split_dataset_records, split_episodes, verify_no_leakage


def _make_fake_records(num_episodes: int = 20, frames_per_ep: int = 12) -> list[dict]:
    records: list[dict] = []
    for ep in range(num_episodes):
        ep_id = f"episode_{ep:04d}"
        for frame_idx in range(frames_per_ep):
            records.append(
                {
                    "episode_id": ep_id,
                    "episode_index": ep,
                    "frame_index": frame_idx,
                    "observation.state": np.zeros((7,), dtype=np.float32),
                }
            )
    return records


def test_split_episodes_90_10_zero_overlap() -> None:
    episode_ids = [f"ep_{i:03d}" for i in range(20) for _ in range(5)]
    train_ids, val_ids = split_episodes(episode_ids, val_ratio=0.10, seed=42)

    assert len(train_ids) == 18
    assert len(val_ids) == 2
    assert set(train_ids).isdisjoint(set(val_ids))


def test_split_dataset_records_keeps_episodes_intact() -> None:
    records = _make_fake_records(num_episodes=20, frames_per_ep=10)
    train_recs, val_recs, train_ids, val_ids = split_dataset_records(records, val_ratio=0.10, seed=7)

    assert len(train_recs) == 180
    assert len(val_recs) == 20
    assert {r["episode_id"] for r in train_recs} == set(train_ids)
    assert {r["episode_id"] for r in val_recs} == set(val_ids)
    verify_no_leakage(train_recs, val_recs)


def test_verify_no_leakage_catches_overlap() -> None:
    train_recs = [{"episode_id": "ep_001"}, {"episode_id": "ep_002"}]
    val_recs = [{"episode_id": "ep_002"}, {"episode_id": "ep_003"}]
    with pytest.raises(AssertionError, match="Zero-overlap assertion failed"):
        verify_no_leakage(train_recs, val_recs)


def test_split_episodes_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        split_episodes(["only_one_ep"], val_ratio=0.10)
    with pytest.raises(ValueError):
        split_episodes(["ep_a", "ep_b"], val_ratio=1.2)
