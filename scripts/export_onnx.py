"""Export the AutoQuest policy to ONNX and verify numerical parity with onnxruntime."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from autoquest.config import DatasetConfig, LoRAConfig
from autoquest.policy import SmolVLALoRAWrapper, build_policy


def export_policy_to_onnx(
    checkpoint_path: str | Path,
    onnx_out_path: str | Path,
    opset: int = 17,
    atol: float = 1e-4,
) -> tuple[Path, float]:
    """Export policy forward pass to ONNX and assert parity against PyTorch."""
    ckpt = Path(checkpoint_path)
    if ckpt.exists():
        policy = SmolVLALoRAWrapper.load_checkpoint(ckpt, map_location="cpu")
    else:
        policy = build_policy(LoRAConfig(), DatasetConfig(), dry_run=True)

    policy.eval()
    h, w = policy.dataset_cfg.image_size
    dummy_pixel_values = torch.randn(1, 3, h, w, dtype=torch.float32)
    dummy_state = torch.tensor([[0.35, 0.0, 0.25, 0.0, 0.2, 0.0, 0.1]], dtype=torch.float32)
    dummy_input_ids = torch.randint(0, policy.lora_cfg.vocab_size, (1, policy.lora_cfg.max_text_len), dtype=torch.long)

    out_path = Path(onnx_out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        policy,
        (dummy_pixel_values, dummy_state, dummy_input_ids),
        str(out_path),
        input_names=["pixel_values", "state", "input_ids"],
        output_names=["action_chunk"],
        dynamic_axes={
            "pixel_values": {0: "batch"},
            "state": {0: "batch"},
            "input_ids": {0: "batch"},
            "action_chunk": {0: "batch"},
        },
        opset_version=opset,
    )

    onnx_model = onnx.load(str(out_path))
    onnx.checker.check_model(onnx_model)

    with torch.no_grad():
        pt_out = policy(dummy_pixel_values, dummy_state, dummy_input_ids).cpu().numpy()

    session = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    ort_out = session.run(
        ["action_chunk"],
        {
            "pixel_values": dummy_pixel_values.numpy(),
            "state": dummy_state.numpy(),
            "input_ids": dummy_input_ids.numpy(),
        },
    )[0]

    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    if max_diff > atol:
        raise AssertionError(f"ONNX parity check failed: max_abs_diff={max_diff:.6e} > atol={atol}")
    return out_path, max_diff


def main() -> None:
    parser = argparse.ArgumentParser(description="Export policy to ONNX and verify onnxruntime parity.")
    parser.add_argument("--checkpoint", default="checkpoints/smolvla_lora/policy.pt", help="Input checkpoint path")
    parser.add_argument("--onnx-out", default="checkpoints/smolvla_lora/policy.onnx", help="Output ONNX path")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version")
    parser.add_argument("--atol", type=float, default=1e-4, help="Parity absolute tolerance")
    args = parser.parse_args()

    out_path, max_diff = export_policy_to_onnx(
        checkpoint_path=args.checkpoint,
        onnx_out_path=args.onnx_out,
        opset=args.opset,
        atol=args.atol,
    )
    print(f"Exported ONNX model to {out_path} | max_abs_diff={max_diff:.3e} (parity OK)")


if __name__ == "__main__":
    main()
