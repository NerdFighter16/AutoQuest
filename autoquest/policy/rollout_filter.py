"""Simulation rollout scorer that filters jerky, out-of-bounds, or unstable chunks."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from autoquest.config import RolloutFilterConfig


@dataclass(slots=True)
class RolloutScore:
    """Detailed evaluation metrics for a single candidate 6-DoF + gripper chunk."""

    is_valid: bool
    overall_score: float
    jerk_score: float
    bounds_score: float
    grasp_score: float
    max_linear_jerk: float
    max_angular_jerk: float
    rejection_reasons: list[str] = field(default_factory=list)


class RolloutFilter:
    """Scores candidate `(T, 7)` action chunks on jerk, workspace bounds, and grasp stability."""

    def __init__(self, cfg: RolloutFilterConfig | None = None) -> None:
        self.cfg = cfg or RolloutFilterConfig()

    def _check_bounds(self, chunk: np.ndarray, reasons: list[str]) -> float:
        """Verify all waypoints remain inside workspace/table and orientation limits."""
        checks = [
            ("x", chunk[:, 0], self.cfg.x_bounds),
            ("y", chunk[:, 1], self.cfg.y_bounds),
            ("z", chunk[:, 2], (max(self.cfg.z_bounds[0], self.cfg.table_z), self.cfg.z_bounds[1])),
            ("roll", chunk[:, 3], self.cfg.roll_bounds),
            ("pitch", chunk[:, 4], self.cfg.pitch_bounds),
            ("yaw", chunk[:, 5], self.cfg.yaw_bounds),
            ("gripper", chunk[:, 6], self.cfg.gripper_bounds),
        ]

        total_points = chunk.shape[0] * len(checks)
        violations = 0
        for name, values, (low, high) in checks:
            out_mask = (values < low) | (values > high)
            count = int(np.sum(out_mask))
            if count > 0:
                violations += count
                if name == "z" and bool(np.any(values < self.cfg.table_z)):
                    reasons.append(f"table_collision(min_z={float(np.min(values)):.3f}<{self.cfg.table_z})")
                else:
                    reasons.append(
                        f"bounds_violation({name}: [{float(np.min(values)):.3f}, {float(np.max(values)):.3f}] "
                        f"outside [{low:.3f}, {high:.3f}])"
                    )
        return max(0.0, 1.0 - (violations / max(1, total_points)) * 4.0)

    def _check_jerk_and_steps(
        self,
        traj: np.ndarray,
        reasons: list[str],
    ) -> tuple[float, float, float]:
        """Score linear/angular step deltas and third-derivative jerk smoothness."""
        dt = self.cfg.dt
        pos = traj[:, :3]
        rpy = traj[:, 3:6]

        pos_step = np.linalg.norm(np.diff(pos, axis=0), axis=1)
        ang_step = np.linalg.norm(np.diff(rpy, axis=0), axis=1)
        max_lin_step = float(np.max(pos_step)) if pos_step.size else 0.0
        max_ang_step = float(np.max(ang_step)) if ang_step.size else 0.0

        if max_lin_step > self.cfg.max_linear_step:
            reasons.append(f"linear_step_exceeded({max_lin_step:.4f}>{self.cfg.max_linear_step})")
        if max_ang_step > self.cfg.max_angular_step:
            reasons.append(f"angular_step_exceeded({max_ang_step:.4f}>{self.cfg.max_angular_step})")

        # Third finite difference divided by dt^3 estimates jerk
        lin_jerk = np.linalg.norm(np.diff(pos, n=3, axis=0) / (dt**3), axis=1)
        ang_jerk = np.linalg.norm(np.diff(rpy, n=3, axis=0) / (dt**3), axis=1)
        max_lin_jerk = float(np.max(lin_jerk)) if lin_jerk.size else 0.0
        max_ang_jerk = float(np.max(ang_jerk)) if ang_jerk.size else 0.0

        if max_lin_jerk > self.cfg.max_linear_jerk:
            reasons.append(f"excessive_linear_jerk({max_lin_jerk:.2f}>{self.cfg.max_linear_jerk})")
        if max_ang_jerk > self.cfg.max_angular_jerk:
            reasons.append(f"excessive_angular_jerk({max_ang_jerk:.2f}>{self.cfg.max_angular_jerk})")

        lin_ratio = max_lin_jerk / max(1e-6, self.cfg.max_linear_jerk)
        ang_ratio = max_ang_jerk / max(1e-6, self.cfg.max_angular_jerk)
        step_ratio = max(
            max_lin_step / max(1e-6, self.cfg.max_linear_step),
            max_ang_step / max(1e-6, self.cfg.max_angular_step),
        )
        jerk_score = float(np.exp(-0.55 * max(lin_ratio, ang_ratio, 0.5 * step_ratio)))
        return jerk_score, max_lin_jerk, max_ang_jerk

    def _check_grasp_stability(self, traj: np.ndarray, reasons: list[str]) -> float:
        """Score gripper smoothness and orientation stability while grasping."""
        grip = traj[:, 6]
        grip_second_diff = np.abs(np.diff(grip, n=2)) if grip.size >= 3 else np.zeros((1,))
        chatter = float(np.max(grip_second_diff))

        if chatter > self.cfg.max_gripper_chatter:
            reasons.append(f"gripper_chatter({chatter:.3f}>{self.cfg.max_gripper_chatter})")

        closed_mask = grip > 0.5
        tilt_penalty = 0.0
        if np.sum(closed_mask) >= 2:
            closed_rpy = traj[closed_mask, 3:5]
            tilt_jitter = float(np.max(np.linalg.norm(np.diff(closed_rpy, axis=0), axis=1)))
            if tilt_jitter > self.cfg.max_angular_step * 0.75:
                tilt_penalty = min(0.5, tilt_jitter)
                reasons.append(f"unstable_grasp_tilt({tilt_jitter:.3f})")

        chatter_ratio = chatter / max(1e-6, self.cfg.max_gripper_chatter)
        grasp_score = max(0.0, 1.0 - 0.5 * chatter_ratio - tilt_penalty)
        if grasp_score < self.cfg.min_grasp_stability:
            reasons.append(f"low_grasp_stability({grasp_score:.3f}<{self.cfg.min_grasp_stability})")
        return float(grasp_score)

    def score(
        self,
        chunk: np.ndarray,
        current_state: np.ndarray | None = None,
    ) -> RolloutScore:
        """Score a candidate action chunk of shape `(T, 7)`."""
        arr = np.asarray(chunk, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != 7 or arr.shape[0] < 4:
            return RolloutScore(
                is_valid=False,
                overall_score=0.0,
                jerk_score=0.0,
                bounds_score=0.0,
                grasp_score=0.0,
                max_linear_jerk=float("inf"),
                max_angular_jerk=float("inf"),
                rejection_reasons=[f"invalid_chunk_shape({arr.shape})"],
            )

        if not np.all(np.isfinite(arr)):
            return RolloutScore(
                is_valid=False,
                overall_score=0.0,
                jerk_score=0.0,
                bounds_score=0.0,
                grasp_score=0.0,
                max_linear_jerk=float("inf"),
                max_angular_jerk=float("inf"),
                rejection_reasons=["non_finite_values"],
            )

        traj = arr
        if current_state is not None:
            state_arr = np.asarray(current_state, dtype=np.float32).reshape(1, 7)
            if np.all(np.isfinite(state_arr)):
                traj = np.concatenate([state_arr, arr], axis=0)

        reasons: list[str] = []
        bounds_score = self._check_bounds(arr, reasons)
        jerk_score, max_lin_jerk, max_ang_jerk = self._check_jerk_and_steps(traj, reasons)
        grasp_score = self._check_grasp_stability(traj, reasons)

        overall_score = float(0.45 * jerk_score + 0.35 * bounds_score + 0.20 * grasp_score)
        is_valid = (len(reasons) == 0) and (overall_score >= self.cfg.min_overall_score)
        return RolloutScore(
            is_valid=is_valid,
            overall_score=overall_score,
            jerk_score=jerk_score,
            bounds_score=bounds_score,
            grasp_score=grasp_score,
            max_linear_jerk=max_lin_jerk,
            max_angular_jerk=max_ang_jerk,
            rejection_reasons=reasons,
        )

    def smooth_and_clamp(
        self,
        chunk: np.ndarray,
        current_state: np.ndarray | None = None,
        passes: int = 24,
    ) -> np.ndarray:
        """Apply temporal smoothing and workspace clamping as a safe fallback recovery."""
        smoothed = np.asarray(chunk, dtype=np.float32).copy()
        anchor = (
            np.asarray(current_state, dtype=np.float32).reshape(7)
            if current_state is not None
            else smoothed[0].copy()
        )
        end_target = smoothed[-1].copy()

        for _ in range(max(1, passes)):
            prev = smoothed.copy()
            if smoothed.shape[0] >= 3:
                smoothed[1:-1] = 0.25 * prev[:-2] + 0.50 * prev[1:-1] + 0.25 * prev[2:]
                smoothed[0] = 0.25 * anchor + 0.50 * prev[0] + 0.25 * prev[1]
                smoothed[-1] = 0.25 * prev[-2] + 0.50 * prev[-1] + 0.25 * end_target

        bounds = [
            self.cfg.x_bounds,
            self.cfg.y_bounds,
            (max(self.cfg.z_bounds[0], self.cfg.table_z), self.cfg.z_bounds[1]),
            self.cfg.roll_bounds,
            self.cfg.pitch_bounds,
            self.cfg.yaw_bounds,
            self.cfg.gripper_bounds,
        ]
        for col, (low, high) in enumerate(bounds):
            smoothed[:, col] = np.clip(smoothed[:, col], low, high)
        return smoothed

    def select_best_chunk(
        self,
        candidates: np.ndarray,
        current_state: np.ndarray | None = None,
    ) -> tuple[int, np.ndarray, RolloutScore]:
        """Score `(K, T, 7)` candidate chunks and return `(best_idx, chunk, score)`."""
        if candidates.ndim != 3 or candidates.shape[0] == 0:
            raise ValueError(f"Expected candidates with shape (K, T, 7), got {candidates.shape}")

        scores = [self.score(candidates[i], current_state=current_state) for i in range(candidates.shape[0])]
        valid_indices = [i for i, s in enumerate(scores) if s.is_valid]
        pool = valid_indices if valid_indices else list(range(len(scores)))
        best_idx = max(pool, key=lambda i: scores[i].overall_score)
        return best_idx, candidates[best_idx], scores[best_idx]
