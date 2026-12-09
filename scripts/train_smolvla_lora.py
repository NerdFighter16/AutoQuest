"""Single-GPU Colab T4 fp16 SmolVLA LoRA training script with CPU --dry-run mode."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from autoquest.config import DatasetConfig, LoRAConfig
from autoquest.data import verify_no_leakage
from autoquest.policy import AutoQuestTrajectoryDataset, build_policy
from scripts.convert_unity_episodes import run_conversion
from scripts.generate_mock_unity_logs import generate_mock_unity_logs


def _ensure_splits(data_dir: Path, dry_run: bool) -> tuple[list[dict], list[dict]]:
    """Load train/val splits, auto-generating small mock splits during --dry-run if missing."""
    train_path = data_dir / "train.pt"
    val_path = data_dir / "val.pt"
    if not (train_path.exists() and val_path.exists()):
        if not dry_run:
            raise FileNotFoundError(
                f"Missing {train_path} or {val_path}. Run convert_unity_episodes.py first."
            )
        raw_tmp = data_dir / "_dryrun_raw"
        generate_mock_unity_logs(raw_tmp, num_episodes=6, num_frames=20, seed=42)
        run_conversion(raw_tmp, data_dir, val_ratio=0.20, seed=42)

    train_records = torch.load(train_path, map_location="cpu", weights_only=False)
    val_records = torch.load(val_path, map_location="cpu", weights_only=False)
    verify_no_leakage(train_records, val_records)
    return train_records, val_records


def _evaluate_loss(
    policy: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> float:
    policy.eval()
    losses: list[float] = []
    with torch.no_grad():
        for batch in val_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = policy.compute_loss(batch)
            losses.append(float(loss.item()))
    return sum(losses) / max(1, len(losses))


def train(args: argparse.Namespace) -> Path:
    """Run LoRA training (or CPU dry-run) and save the resulting checkpoint."""
    data_dir = Path(args.data_dir)
    train_records, val_records = _ensure_splits(data_dir, dry_run=args.dry_run)

    dataset_cfg = DatasetConfig(processed_dir=str(data_dir))
    lora_cfg = LoRAConfig(
        batch_size=4 if args.dry_run else args.batch_size,
        learning_rate=args.lr,
        num_epochs=1 if args.dry_run else args.epochs,
        use_fp16=not args.no_fp16,
        checkpoint_dir=args.out_dir,
    )

    device = torch.device("cuda" if torch.cuda.is_available() and not args.dry_run else "cpu")
    use_amp = device.type == "cuda" and lora_cfg.use_fp16

    policy = build_policy(lora_cfg=lora_cfg, dataset_cfg=dataset_cfg, dry_run=args.dry_run).to(device)
    summary = policy.parameter_summary()
    print(
        f"Policy backend={policy.backend} | device={device} | fp16={use_amp} | "
        f"trainable={summary['trainable_params']}/{summary['total_params']} ({summary['trainable_pct']}%)"
    )

    train_ds = AutoQuestTrajectoryDataset(train_records, lora_cfg.max_text_len, lora_cfg.vocab_size)
    val_ds = AutoQuestTrajectoryDataset(val_records, lora_cfg.max_text_len, lora_cfg.vocab_size)
    train_loader = DataLoader(train_ds, batch_size=lora_cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=lora_cfg.batch_size, shuffle=False)

    trainable_params = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lora_cfg.learning_rate, weight_decay=lora_cfg.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    max_steps = 4 if args.dry_run else None
    for epoch in range(1, lora_cfg.num_epochs + 1):
        policy.train()
        running_loss = 0.0
        steps = 0
        optimizer.zero_grad(set_to_none=True)

        for step_idx, batch in enumerate(train_loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = policy.compute_loss(batch) / lora_cfg.grad_accum_steps

            scaler.scale(loss).backward()
            if step_idx % lora_cfg.grad_accum_steps == 0 or step_idx == len(train_loader) or (max_steps and step_idx >= max_steps):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            running_loss += float(loss.item()) * lora_cfg.grad_accum_steps
            steps += 1
            if max_steps is not None and steps >= max_steps:
                break

        val_loss = _evaluate_loss(policy, val_loader, device, use_amp)
        print(f"Epoch {epoch}/{lora_cfg.num_epochs} | train_loss={running_loss / max(1, steps):.5f} | val_loss={val_loss:.5f}")

    ckpt_path = policy.save_checkpoint(Path(args.out_dir) / "policy.pt")
    print(f"Saved checkpoint to {ckpt_path}")
    return ckpt_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SmolVLA LoRA policy (Colab T4 fp16 or CPU dry-run).")
    parser.add_argument("--data-dir", default="data/processed", help="Processed splits directory")
    parser.add_argument("--out-dir", default="checkpoints/smolvla_lora", help="Checkpoint output directory")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--no-fp16", action="store_true", help="Disable CUDA fp16 autocast")
    parser.add_argument("--dry-run", action="store_true", help="Run fast CPU verification with fallback policy")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
