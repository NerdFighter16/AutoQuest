"""Convert Unity Perception episode logs into LeRobot trajectory samples."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from autoquest.config import DatasetConfig


def _load_image_chw(image_path: Path, image_size: tuple[int, int]) -> np.ndarray:
    """Load an RGB image resized to (H, W) as float32 CHW in [0, 1]."""
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Failed to read image frame: {image_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    target_h, target_w = image_size
    if rgb.shape[0] != target_h or rgb.shape[1] != target_w:
        rgb = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_AREA)
    chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
    return chw


def _build_action_chunk(states: np.ndarray, start_idx: int, chunk_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Slice future action chunk of length `chunk_size` with edge-repeat padding."""
    total_steps = states.shape[0]
    chunk = np.zeros((chunk_size, states.shape[1]), dtype=np.float32)
    is_pad = np.zeros((chunk_size,), dtype=bool)
    for offset in range(chunk_size):
        target_idx = start_idx + offset + 1
        if target_idx < total_steps:
            chunk[offset] = states[target_idx]
        else:
            chunk[offset] = states[-1]
            is_pad[offset] = True
    return chunk, is_pad


def _parse_unity_poses(episode_dir: Path) -> list[dict[str, Any]]:
    """Load per-frame 6-DoF pose logs from poses.json or Unity SOLO captures."""
    poses_path = episode_dir / "poses.json"
    if poses_path.exists():
        with poses_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list) or not data:
            raise ValueError(f"Expected non-empty pose list in {poses_path}")
        return data

    captures_path = episode_dir / "captures.json"
    if captures_path.exists():
        with captures_path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        captures = raw.get("captures", [])
        if not captures:
            raise ValueError(f"No captures found in {captures_path}")
        parsed: list[dict[str, Any]] = []
        for idx, cap in enumerate(captures):
            pose = cap.get("pose_6dof", [0.4, 0.0, 0.25, 0.0, 0.0, 0.0])
            parsed.append(
                {
                    "frame_idx": cap.get("frame_idx", idx),
                    "timestamp_ms": cap.get("timestamp_ms", idx * (1000.0 / 30.0)),
                    "filename": cap.get("filename", f"frames/frame_{idx:04d}.png"),
                    "pose_6dof": pose,
                    "gripper": float(cap.get("gripper", 0.0)),
                }
            )
        return parsed

    raise FileNotFoundError(f"No poses.json or captures.json found in {episode_dir}")


def convert_episode(
    episode_dir: Path,
    episode_index: int,
    cfg: DatasetConfig,
    embed_images: bool = False,
) -> list[dict[str, Any]]:
    """Convert one Unity Perception episode directory into LeRobot-formatted records."""
    metadata_path = episode_dir / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing metadata.json in {episode_dir}")
    with metadata_path.open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    episode_id = str(metadata.get("episode_id", episode_dir.name))
    prompt = str(metadata.get("prompt", "pick up the target object"))
    pose_entries = _parse_unity_poses(episode_dir)

    states = np.asarray(
        [list(entry["pose_6dof"]) + [float(entry.get("gripper", 0.0))] for entry in pose_entries],
        dtype=np.float32,
    )
    if states.ndim != 2 or states.shape[1] != cfg.action_dim:
        raise ValueError(
            f"Episode {episode_id} state shape {states.shape} does not match action_dim={cfg.action_dim}"
        )

    records: list[dict[str, Any]] = []
    for idx, entry in enumerate(pose_entries):
        rel_img = entry.get("filename", f"frames/frame_{idx:04d}.png")
        img_path = episode_dir / rel_img
        if not img_path.exists():
            img_path = episode_dir / "frames" / f"frame_{idx:04d}.png"
        if not img_path.exists():
            raise FileNotFoundError(f"Missing image frame: {img_path}")

        action_chunk, action_is_pad = _build_action_chunk(states, idx, cfg.action_chunk_size)
        timestamp_s = float(entry.get("timestamp_ms", idx * (1000.0 / cfg.fps))) / 1000.0
        record: dict[str, Any] = {
            "episode_id": episode_id,
            "episode_index": episode_index,
            "frame_index": idx,
            "timestamp": timestamp_s,
            "image_path": str(img_path.resolve()),
            "image_size": cfg.image_size,
            "observation.state": states[idx].copy(),
            "action": action_chunk,
            "action_is_pad": action_is_pad,
            "task": prompt,
            "scene": str(metadata.get("scene", "default")),
        }
        if embed_images:
            record["observation.images.top"] = _load_image_chw(img_path, cfg.image_size)
        records.append(record)
    return records


def convert_unity_dataset(
    raw_dir: str | Path,
    output_dir: str | Path,
    cfg: DatasetConfig,
    embed_images: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Convert all Unity episode folders under `raw_dir` and save LeRobot metadata."""
    raw_path = Path(raw_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    episode_dirs = sorted(
        [p for p in raw_path.iterdir() if p.is_dir() and (p / "metadata.json").exists()]
    )
    if not episode_dirs:
        raise FileNotFoundError(f"No valid Unity episode directories found in {raw_path}")

    all_records: list[dict[str, Any]] = []
    episode_summaries: list[dict[str, Any]] = []

    for ep_idx, ep_dir in enumerate(episode_dirs):
        ep_records = convert_episode(ep_dir, ep_idx, cfg, embed_images=embed_images)
        all_records.extend(ep_records)
        episode_summaries.append(
            {
                "episode_index": ep_idx,
                "episode_id": ep_records[0]["episode_id"],
                "length": len(ep_records),
                "task": ep_records[0]["task"],
                "scene": ep_records[0]["scene"],
            }
        )

    info = {
        "codebase_version": "lerobot-v2.1-compatible",
        "robot_type": "autoquest_6dof_arm",
        "fps": cfg.fps,
        "action_chunk_size": cfg.action_chunk_size,
        "total_episodes": len(episode_summaries),
        "total_frames": len(all_records),
        "features": {
            "observation.images.top": {"dtype": "float32", "shape": [3, *cfg.image_size]},
            "observation.state": {"dtype": "float32", "shape": [cfg.action_dim]},
            "action": {"dtype": "float32", "shape": [cfg.action_chunk_size, cfg.action_dim]},
            "action_is_pad": {"dtype": "bool", "shape": [cfg.action_chunk_size]},
        },
    }

    with (out_path / "info.json").open("w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    with (out_path / "episodes.jsonl").open("w", encoding="utf-8") as f:
        for summary in episode_summaries:
            f.write(json.dumps(summary) + "\n")

    torch.save(all_records, out_path / "all_trajectories.pt")
    return all_records, info
