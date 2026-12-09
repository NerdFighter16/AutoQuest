"""End-to-end smoke tests for Unity conversion, fallback LoRA policy, and ONNX parity."""

from __future__ import annotations

from pathlib import Path

import torch

from autoquest.config import DatasetConfig, LoRAConfig
from autoquest.data import convert_unity_dataset, split_dataset_records, verify_no_leakage
from autoquest.policy import AutoQuestTrajectoryDataset, build_policy
from scripts.export_onnx import export_policy_to_onnx
from scripts.generate_mock_unity_logs import generate_mock_unity_logs


def test_unity_conversion_and_onnx_parity(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    ckpt_path = tmp_path / "policy.pt"
    onnx_path = tmp_path / "policy.onnx"

    generate_mock_unity_logs(raw_dir, num_episodes=4, num_frames=18, image_size=224, seed=11)
    cfg = DatasetConfig(raw_dir=str(raw_dir), processed_dir=str(proc_dir), action_chunk_size=16)
    records, info = convert_unity_dataset(raw_dir, proc_dir, cfg)

    assert info["total_episodes"] == 4
    assert info["total_frames"] == 72

    train_recs, val_recs, _, _ = split_dataset_records(records, val_ratio=0.25, seed=11)
    verify_no_leakage(train_recs, val_recs)

    ds = AutoQuestTrajectoryDataset(train_recs)
    sample = ds[0]
    assert sample["pixel_values"].shape == (3, 224, 224)
    assert sample["state"].shape == (7,)
    assert sample["action"].shape == (16, 7)
    assert sample["action_is_pad"].shape == (16,)

    policy = build_policy(LoRAConfig(), cfg, dry_run=True)
    batch = {k: v.unsqueeze(0) for k, v in sample.items()}
    loss = policy.compute_loss(batch)
    assert torch.isfinite(loss)
    policy.save_checkpoint(ckpt_path)

    exported_path, max_diff = export_policy_to_onnx(ckpt_path, onnx_path, atol=1e-4)
    assert exported_path.exists()
    assert max_diff < 1e-4
