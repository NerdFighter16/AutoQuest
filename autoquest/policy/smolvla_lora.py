"""SmolVLA + PEFT LoRA wrapper for Colab T4 fp16 training and CPU dry-run fallback."""

from __future__ import annotations

import importlib
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

from autoquest.config import DatasetConfig, LoRAConfig
from autoquest.data.unity_converter import _load_image_chw


def tokenize_prompt(prompt: str, max_len: int = 32, vocab_size: int = 256) -> torch.Tensor:
    """Deterministically encode a text prompt into int64 token IDs of length `max_len`."""
    encoded = [b % vocab_size for b in prompt.encode("utf-8")[:max_len]]
    if len(encoded) < max_len:
        encoded.extend([0] * (max_len - len(encoded)))
    return torch.tensor(encoded, dtype=torch.long)


class AutoQuestTrajectoryDataset(Dataset):
    """PyTorch Dataset backed by converted LeRobot trajectory records."""

    def __init__(self, records: list[dict[str, Any]], max_text_len: int = 32, vocab_size: int = 256) -> None:
        self.records = records
        self.max_text_len = max_text_len
        self.vocab_size = vocab_size

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rec = self.records[idx]
        if "observation.images.top" in rec:
            img_arr = np.asarray(rec["observation.images.top"])
            if img_arr.dtype == np.uint8:
                img_arr = img_arr.astype(np.float32) / 255.0
            image = torch.as_tensor(img_arr, dtype=torch.float32)
        else:
            img_size = tuple(rec.get("image_size", (224, 224)))
            image = torch.from_numpy(_load_image_chw(Path(rec["image_path"]), img_size))
        state = torch.as_tensor(np.asarray(rec["observation.state"]), dtype=torch.float32)
        action = torch.as_tensor(np.asarray(rec["action"]), dtype=torch.float32)
        action_is_pad = torch.as_tensor(np.asarray(rec["action_is_pad"]), dtype=torch.bool)
        input_ids = tokenize_prompt(str(rec["task"]), self.max_text_len, self.vocab_size)
        return {
            "pixel_values": image,
            "state": state,
            "input_ids": input_ids,
            "action": action,
            "action_is_pad": action_is_pad,
        }


class LoRALinear(nn.Module):
    """Lightweight rank-decomposed LoRA adapter layer (ONNX-exportable, CPU-friendly)."""

    def __init__(self, base: nn.Linear, r: int = 16, lora_alpha: int = 32, dropout: float = 0.05) -> None:
        super().__init__()
        self.base = base
        self.r = r
        self.scaling = float(lora_alpha) / float(max(1, r))
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        for p in self.base.parameters():
            p.requires_grad = False

        self.lora_a = nn.Parameter(torch.empty((r, base.in_features)))
        self.lora_b = nn.Parameter(torch.zeros((base.out_features, r)))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = torch.matmul(self.dropout(x), self.lora_a.t())
        lora_out = torch.matmul(lora_out, self.lora_b.t()) * self.scaling
        return base_out + lora_out


class LightweightVLAPolicy(nn.Module):
    """Compact Vision-Language-Action policy predicting 16x7 residual 6-DoF+gripper chunks."""

    def __init__(
        self,
        action_chunk_size: int = 16,
        action_dim: int = 7,
        hidden_dim: int = 128,
        vocab_size: int = 256,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.action_chunk_size = action_chunk_size
        self.action_dim = action_dim

        self.vision_encoder = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=5, stride=4, padding=2),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, hidden_dim),
            nn.GELU(),
        )
        self.text_embedding = nn.Embedding(vocab_size, hidden_dim // 2, padding_idx=0)
        self.state_proj = nn.Sequential(
            nn.Linear(action_dim, hidden_dim // 2),
            nn.GELU(),
        )
        fused_dim = hidden_dim + (hidden_dim // 2) + (hidden_dim // 2)
        self.q_proj = LoRALinear(nn.Linear(fused_dim, hidden_dim), r=lora_r, lora_alpha=lora_alpha, dropout=lora_dropout)
        self.o_proj = LoRALinear(nn.Linear(hidden_dim, hidden_dim), r=lora_r, lora_alpha=lora_alpha, dropout=lora_dropout)
        self.act = nn.GELU()
        self.action_head = nn.Linear(hidden_dim, action_chunk_size * action_dim)

    def forward(
        self,
        pixel_values: torch.Tensor,
        state: torch.Tensor,
        input_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Predict action chunk `(B, chunk_size, 7)` anchored around current `state`."""
        vis_feat = self.vision_encoder(pixel_values)
        txt_feat = self.text_embedding(input_ids).mean(dim=1)
        state_feat = self.state_proj(state)

        fused = torch.cat([vis_feat, txt_feat, state_feat], dim=-1)
        h = self.act(self.q_proj(fused))
        h = self.act(self.o_proj(h))
        deltas = self.action_head(h).reshape(-1, self.action_chunk_size, self.action_dim)

        # Bound per-chunk displacement so initial predictions stay within smooth arm steps
        bounded_deltas = torch.tanh(deltas) * 0.15
        chunk = state.unsqueeze(1) + bounded_deltas
        gripper = torch.clamp(chunk[:, :, 6:7], 0.0, 1.0)
        return torch.cat([chunk[:, :, :6], gripper], dim=-1)


class SmolVLALoRAWrapper(nn.Module):
    """Unified wrapper supporting `lerobot/smolvla_base` + PEFT LoRA or CPU fallback."""

    def __init__(
        self,
        model: nn.Module,
        backend: str,
        lora_cfg: LoRAConfig,
        dataset_cfg: DatasetConfig,
    ) -> None:
        super().__init__()
        self.model = model
        self.backend = backend
        self.lora_cfg = lora_cfg
        self.dataset_cfg = dataset_cfg

    def parameter_summary(self) -> dict[str, float | int]:
        """Return total and trainable parameter counts."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        pct = (100.0 * trainable / total) if total > 0 else 0.0
        return {
            "total_params": total,
            "trainable_params": trainable,
            "trainable_pct": round(pct, 3),
        }

    def forward(
        self,
        pixel_values: torch.Tensor,
        state: torch.Tensor,
        input_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass returning `(B, action_chunk_size, action_dim)`."""
        if self.backend == "fallback":
            return self.model(pixel_values, state, input_ids)

        batch = {
            "observation.images.top": pixel_values,
            "observation.state": state,
            "input_ids": input_ids,
        }
        out = self.model.select_action(batch) if hasattr(self.model, "select_action") else self.model(batch)
        if isinstance(out, dict):
            out = out["action"]
        if out.ndim == 2:
            out = out.unsqueeze(1).expand(-1, self.dataset_cfg.action_chunk_size, -1)
        return out

    def compute_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute masked MSE loss over predicted vs. ground-truth action chunks."""
        preds = self.forward(batch["pixel_values"], batch["state"], batch["input_ids"])
        target = batch["action"]
        mask = (~batch["action_is_pad"]).unsqueeze(-1).to(preds.dtype)
        sq_err = ((preds - target) ** 2) * mask
        denom = torch.clamp(mask.sum() * preds.shape[-1], min=1.0)
        return sq_err.sum() / denom

    def save_checkpoint(self, path: str | Path) -> Path:
        """Save policy weights and configs to a portable PyTorch checkpoint."""
        ckpt_path = Path(path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "backend": self.backend,
            "state_dict": self.state_dict(),
            "lora_cfg": asdict(self.lora_cfg),
            "dataset_cfg": asdict(self.dataset_cfg),
        }
        torch.save(payload, ckpt_path)
        return ckpt_path

    @classmethod
    def load_checkpoint(cls, path: str | Path, map_location: str = "cpu") -> "SmolVLALoRAWrapper":
        """Load a saved AutoQuest policy checkpoint."""
        payload = torch.load(path, map_location=map_location, weights_only=False)
        lora_dict = dict(payload["lora_cfg"])
        lora_dict["target_modules"] = tuple(lora_dict["target_modules"])
        lora_cfg = LoRAConfig(**lora_dict)

        ds_dict = dict(payload["dataset_cfg"])
        ds_dict["image_size"] = tuple(ds_dict["image_size"])
        dataset_cfg = DatasetConfig(**ds_dict)

        wrapper = build_policy(
            lora_cfg=lora_cfg,
            dataset_cfg=dataset_cfg,
            dry_run=(payload["backend"] == "fallback"),
        )
        wrapper.load_state_dict(payload["state_dict"])
        return wrapper


def _build_smolvla_peft(lora_cfg: LoRAConfig) -> nn.Module:
    """Load `lerobot/smolvla_base` and wrap attention projections with PEFT LoRA."""
    lerobot_smolvla = importlib.import_module("lerobot.common.policies.smolvla.modeling_smolvla")
    peft_mod = importlib.import_module("peft")

    base_policy = lerobot_smolvla.SmolVLAPolicy.from_pretrained(lora_cfg.model_id)
    peft_config = peft_mod.LoraConfig(
        r=lora_cfg.r,
        lora_alpha=lora_cfg.lora_alpha,
        lora_dropout=lora_cfg.lora_dropout,
        target_modules=list(lora_cfg.target_modules),
        bias="none",
    )
    return peft_mod.get_peft_model(base_policy, peft_config)


def build_policy(
    lora_cfg: LoRAConfig,
    dataset_cfg: DatasetConfig,
    dry_run: bool = False,
) -> SmolVLALoRAWrapper:
    """Build SmolVLA+PEFT LoRA on GPU when available, or lightweight fallback on CPU/dry-run."""
    has_lerobot = importlib.util.find_spec("lerobot") is not None
    has_peft = importlib.util.find_spec("peft") is not None

    if not dry_run and has_lerobot and has_peft and torch.cuda.is_available():
        model = _build_smolvla_peft(lora_cfg)
        return SmolVLALoRAWrapper(model=model, backend="smolvla_peft", lora_cfg=lora_cfg, dataset_cfg=dataset_cfg)

    fallback = LightweightVLAPolicy(
        action_chunk_size=dataset_cfg.action_chunk_size,
        action_dim=dataset_cfg.action_dim,
        hidden_dim=lora_cfg.hidden_dim,
        vocab_size=lora_cfg.vocab_size,
        lora_r=lora_cfg.r,
        lora_alpha=lora_cfg.lora_alpha,
        lora_dropout=lora_cfg.lora_dropout,
    )
    return SmolVLALoRAWrapper(model=fallback, backend="fallback", lora_cfg=lora_cfg, dataset_cfg=dataset_cfg)
