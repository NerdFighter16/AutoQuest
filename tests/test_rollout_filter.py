"""Tests for simulation rollout filtering of candidate 6-DoF action chunks."""

from __future__ import annotations

import numpy as np

from autoquest.config import RolloutFilterConfig
from autoquest.policy.rollout_filter import RolloutFilter


def _smooth_chunk(steps: int = 16) -> tuple[np.ndarray, np.ndarray]:
    start = np.array([0.30, -0.10, 0.30, 0.0, 0.20, 0.0, 0.0], dtype=np.float32)
    goal = np.array([0.48, 0.08, 0.16, 0.05, 0.25, 0.15, 0.90], dtype=np.float32)
    alphas = 0.5 * (1.0 - np.cos(np.pi * np.linspace(1.0 / steps, 1.0, steps)))
    chunk = start[None, :] * (1.0 - alphas[:, None]) + goal[None, :] * alphas[:, None]
    return start, chunk.astype(np.float32)


def test_smooth_in_bounds_trajectory_passes() -> None:
    rf = RolloutFilter(RolloutFilterConfig())
    state, chunk = _smooth_chunk()
    score = rf.score(chunk, current_state=state)

    assert score.is_valid
    assert score.rejection_reasons == []
    assert score.overall_score >= 0.70
    assert score.bounds_score == 1.0


def test_jerky_trajectory_is_rejected() -> None:
    rf = RolloutFilter(RolloutFilterConfig())
    state, chunk = _smooth_chunk()
    # Inject high-frequency alternating spikes in x/y/z
    for i in range(chunk.shape[0]):
        sign = 1.0 if i % 2 == 0 else -1.0
        chunk[i, :3] += sign * np.array([0.09, 0.09, 0.05], dtype=np.float32)

    score = rf.score(chunk, current_state=state)
    assert not score.is_valid
    assert any("jerk" in r or "step_exceeded" in r for r in score.rejection_reasons)


def test_table_collision_is_rejected() -> None:
    rf = RolloutFilter(RolloutFilterConfig())
    state, chunk = _smooth_chunk()
    chunk[5:, 2] = -0.05  # Below table_z=0.02

    score = rf.score(chunk, current_state=state)
    assert not score.is_valid
    assert any("table_collision" in r for r in score.rejection_reasons)


def test_gripper_chatter_is_rejected() -> None:
    rf = RolloutFilter(RolloutFilterConfig())
    state, chunk = _smooth_chunk()
    chunk[:, 6] = np.array([0.0, 1.0] * (chunk.shape[0] // 2), dtype=np.float32)

    score = rf.score(chunk, current_state=state)
    assert not score.is_valid
    assert any("gripper_chatter" in r for r in score.rejection_reasons)


def test_select_best_chunk_picks_smooth_candidate() -> None:
    rf = RolloutFilter(RolloutFilterConfig())
    state, good = _smooth_chunk()

    jerky = good.copy()
    jerky[2::2, 0] += 0.10
    unsafe = good.copy()
    unsafe[:, 2] = -0.10

    candidates = np.stack([jerky, unsafe, good], axis=0)
    best_idx, chosen, score = rf.select_best_chunk(candidates, current_state=state)

    assert best_idx == 2
    assert score.is_valid
    assert np.allclose(chosen, good)
