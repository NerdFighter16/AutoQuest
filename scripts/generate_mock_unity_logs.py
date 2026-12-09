"""Generate synthetic Unity Perception episodes with randomized spawns and lighting."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

PROMPTS = [
    ("pick up the red cube", (45, 45, 220)),
    ("place the blue cylinder in the bin", (215, 95, 40)),
    ("grasp the green block from the table", (55, 195, 70)),
    ("move the yellow marker to the target zone", (40, 210, 225)),
]


def _render_tabletop_frame(
    rng: np.random.Generator,
    image_size: int,
    ee_xyz: np.ndarray,
    obj_xyz: np.ndarray,
    obj_bgr: tuple[int, int, int],
    ambient_gain: float,
    ambient_bias: np.ndarray,
) -> np.ndarray:
    """Render a synthetic 2D projection of the tabletop scene with domain randomization."""
    img = np.full((image_size, image_size, 3), 185.0, dtype=np.float32)

    # Tabletop gradient & subtle texture noise
    y_grad = np.linspace(0.85, 1.15, image_size, dtype=np.float32)[:, None, None]
    img *= y_grad
    img += rng.normal(0.0, 4.5, size=img.shape).astype(np.float32)
    img = img * ambient_gain + ambient_bias
    frame = np.clip(img, 0, 255).astype(np.uint8)

    def world_to_px(xyz: np.ndarray) -> tuple[int, int]:
        u = int(np.clip((xyz[1] + 0.40) / 0.80 * (image_size - 1), 8, image_size - 9))
        v = int(np.clip((0.75 - xyz[0]) / 0.60 * (image_size - 1), 8, image_size - 9))
        return u, v

    obj_px = world_to_px(obj_xyz)
    ee_px = world_to_px(ee_xyz)

    # Target object footprint
    size = max(8, int(image_size * 0.06))
    cv2.rectangle(
        frame,
        (obj_px[0] - size, obj_px[1] - size),
        (obj_px[0] + size, obj_px[1] + size),
        obj_bgr,
        thickness=-1,
    )
    # End-effector marker
    cv2.circle(frame, ee_px, max(5, int(image_size * 0.035)), (30, 30, 30), thickness=-1)
    cv2.circle(frame, ee_px, max(3, int(image_size * 0.02)), (235, 235, 235), thickness=2)
    return frame


def generate_mock_unity_logs(
    out_dir: str | Path,
    num_episodes: int = 20,
    num_frames: int = 24,
    image_size: int = 224,
    seed: int = 42,
) -> Path:
    """Create synthetic Unity Perception episode folders with poses, RGB frames, and metadata."""
    rng = np.random.default_rng(seed)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    for ep_idx in range(num_episodes):
        ep_id = f"episode_{ep_idx:04d}"
        ep_dir = out_path / ep_id
        frames_dir = ep_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)

        prompt, obj_bgr = PROMPTS[ep_idx % len(PROMPTS)]
        start_xyz = np.array(
            [rng.uniform(0.25, 0.38), rng.uniform(-0.22, 0.22), rng.uniform(0.28, 0.42)],
            dtype=np.float32,
        )
        target_xyz = np.array(
            [rng.uniform(0.42, 0.62), rng.uniform(-0.22, 0.22), rng.uniform(0.08, 0.16)],
            dtype=np.float32,
        )
        start_rpy = np.array([rng.uniform(-0.15, 0.15), rng.uniform(0.1, 0.4), rng.uniform(-0.5, 0.5)], dtype=np.float32)
        target_rpy = np.array([0.0, 0.35, rng.uniform(-0.4, 0.4)], dtype=np.float32)

        ambient_gain = float(rng.uniform(0.75, 1.25))
        ambient_bias = rng.uniform(-18.0, 18.0, size=(1, 1, 3)).astype(np.float32)

        poses: list[dict] = []
        for t in range(num_frames):
            # Minimum-jerk-like smooth cosine blend
            alpha = 0.5 * (1.0 - np.cos(np.pi * t / max(1, num_frames - 1)))
            xyz = (1.0 - alpha) * start_xyz + alpha * target_xyz
            # Slight arc lift mid-trajectory
            xyz[2] += float(0.06 * np.sin(np.pi * alpha))
            rpy = (1.0 - alpha) * start_rpy + alpha * target_rpy
            gripper = float(1.0 / (1.0 + np.exp(-10.0 * (alpha - 0.65))))

            frame_name = f"frames/frame_{t:04d}.png"
            img = _render_tabletop_frame(
                rng=rng,
                image_size=image_size,
                ee_xyz=xyz,
                obj_xyz=target_xyz,
                obj_bgr=obj_bgr,
                ambient_gain=ambient_gain,
                ambient_bias=ambient_bias,
            )
            cv2.imwrite(str(ep_dir / frame_name), img)

            poses.append(
                {
                    "frame_idx": t,
                    "timestamp_ms": round(t * (1000.0 / 30.0), 3),
                    "filename": frame_name,
                    "pose_6dof": [round(float(v), 6) for v in (*xyz, *rpy)],
                    "gripper": round(gripper, 6),
                }
            )

        metadata = {
            "episode_id": ep_id,
            "prompt": prompt,
            "scene": f"tabletop_rand_{ep_idx % 4}",
            "fps": 30,
            "success": True,
        }
        with (ep_dir / "metadata.json").open("w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
        with (ep_dir / "poses.json").open("w", encoding="utf-8") as f:
            json.dump(poses, f, indent=2)

    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic Unity Perception logs.")
    parser.add_argument("--out-dir", default="data/raw_unity_logs", help="Output directory for raw episodes")
    parser.add_argument("--episodes", type=int, default=20, help="Number of episodes to generate")
    parser.add_argument("--frames", type=int, default=24, help="Frames per episode")
    parser.add_argument("--image-size", type=int, default=224, help="Square RGB frame size")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed")
    args = parser.parse_args()

    out = generate_mock_unity_logs(
        out_dir=args.out_dir,
        num_episodes=args.episodes,
        num_frames=args.frames,
        image_size=args.image_size,
        seed=args.seed,
    )
    print(f"Generated {args.episodes} mock Unity episodes ({args.frames} frames each) in {out}")


if __name__ == "__main__":
    main()
