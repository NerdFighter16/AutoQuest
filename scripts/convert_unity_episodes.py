"""CLI to convert Unity Perception episodes into leak-free LeRobot train/val splits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from autoquest.config import DatasetConfig
from autoquest.data import convert_unity_dataset, split_dataset_records, verify_no_leakage


def run_conversion(
    raw_dir: str | Path,
    out_dir: str | Path,
    val_ratio: float = 0.10,
    chunk_size: int = 16,
    seed: int = 42,
) -> dict:
    """Convert raw Unity episodes and persist leak-free train.pt / val.pt splits."""
    cfg = DatasetConfig(
        raw_dir=str(raw_dir),
        processed_dir=str(out_dir),
        action_chunk_size=chunk_size,
        val_ratio=val_ratio,
        seed=seed,
    )
    records, info = convert_unity_dataset(raw_dir, out_dir, cfg)
    train_records, val_records, train_ids, val_ids = split_dataset_records(
        records, val_ratio=val_ratio, seed=seed
    )
    verify_no_leakage(train_records, val_records)

    out_path = Path(out_dir)
    torch.save(train_records, out_path / "train.pt")
    torch.save(val_records, out_path / "val.pt")

    manifest = {
        "total_episodes": info["total_episodes"],
        "total_frames": info["total_frames"],
        "train_episodes": len(train_ids),
        "val_episodes": len(val_ids),
        "train_frames": len(train_records),
        "val_frames": len(val_records),
        "train_episode_ids": train_ids,
        "val_episode_ids": val_ids,
        "zero_episode_leakage_verified": True,
    }
    with (out_path / "split_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Unity logs to leak-free LeRobot splits.")
    parser.add_argument("--raw-dir", default="data/raw_unity_logs", help="Raw Unity Perception episodes dir")
    parser.add_argument("--out-dir", default="data/processed", help="Output directory for processed splits")
    parser.add_argument("--val-ratio", type=float, default=0.10, help="Validation episode ratio")
    parser.add_argument("--chunk-size", type=int, default=16, help="Action chunk horizon")
    parser.add_argument("--seed", type=int, default=42, help="Split seed")
    args = parser.parse_args()

    manifest = run_conversion(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        val_ratio=args.val_ratio,
        chunk_size=args.chunk_size,
        seed=args.seed,
    )
    print(
        f"Converted {manifest['total_episodes']} episodes ({manifest['total_frames']} frames) -> "
        f"train={manifest['train_episodes']} eps ({manifest['train_frames']} frames), "
        f"val={manifest['val_episodes']} eps ({manifest['val_frames']} frames) | "
        f"leakage_free={manifest['zero_episode_leakage_verified']}"
    )


if __name__ == "__main__":
    main()
