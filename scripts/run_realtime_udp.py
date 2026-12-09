"""Run ONNX inference + RolloutFilter + deterministic 30 FPS UDP Protobuf streaming."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from autoquest.config import DatasetConfig, LoRAConfig, RolloutFilterConfig, UDPStreamConfig
from autoquest.control import DeterministicUDPStreamer, LoopbackUDPReceiver, TelemetryStats
from autoquest.policy import RolloutFilter, tokenize_prompt
from scripts.export_onnx import export_policy_to_onnx


def run_realtime_stream(
    onnx_path: str | Path = "checkpoints/smolvla_lora/policy.onnx",
    host: str = "127.0.0.1",
    port: int = 9000,
    frames: int = 60,
    target_fps: float = 30.0,
    prompt: str = "pick up the red cube",
    loopback: bool = True,
) -> tuple[TelemetryStats, int]:
    """Execute ONNX inference + rollout filtering + 30 FPS UDP streaming."""
    model_path = Path(onnx_path)
    if not model_path.exists():
        ckpt_path = model_path.with_suffix(".pt")
        export_policy_to_onnx(checkpoint_path=ckpt_path, onnx_out_path=model_path)

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    ds_cfg = DatasetConfig()
    lora_cfg = LoRAConfig()
    rf = RolloutFilter(RolloutFilterConfig())

    h, w = ds_cfg.image_size
    rng = np.random.default_rng(7)
    input_ids = tokenize_prompt(prompt, lora_cfg.max_text_len, lora_cfg.vocab_size).unsqueeze(0).numpy()
    state = np.array([[0.35, 0.0, 0.25, 0.0, 0.2, 0.0, 0.1]], dtype=np.float32)

    receiver = LoopbackUDPReceiver(host=host, port=port) if loopback else None
    actual_port = port
    if receiver is not None:
        actual_port = receiver.start()

    udp_cfg = UDPStreamConfig(host=host, port=actual_port, target_fps=target_fps)

    def next_command(frame_idx: int) -> tuple[np.ndarray, bool]:
        nonlocal state
        # Synthetic live camera tensor + smooth state feedback
        pixel_values = (0.5 + 0.05 * np.sin(frame_idx * 0.1) + rng.normal(0.0, 0.01, (1, 3, h, w))).astype(np.float32)
        chunk = session.run(
            ["action_chunk"],
            {"pixel_values": pixel_values, "state": state, "input_ids": input_ids},
        )[0][0]

        score = rf.score(chunk, current_state=state[0])
        if not score.is_valid:
            chunk = rf.smooth_and_clamp(chunk, current_state=state[0])
            score = rf.score(chunk, current_state=state[0])

        next_action = chunk[0].copy()
        state = next_action.reshape(1, 7).astype(np.float32)
        return next_action, score.is_valid

    try:
        with DeterministicUDPStreamer(udp_cfg) as streamer:
            stats = streamer.stream(next_command, num_frames=frames)
        received_count = 0
        if receiver is not None:
            # Allow final loopback datagram to settle in background thread
            import time

            deadline = time.perf_counter() + 0.25
            while len(receiver.commands) < frames and time.perf_counter() < deadline:
                time.sleep(0.005)
            received_count = len(receiver.commands)
        return stats, received_count
    finally:
        if receiver is not None:
            receiver.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ONNX inference + RolloutFilter + 30 FPS UDP stream.")
    parser.add_argument("--onnx", default="checkpoints/smolvla_lora/policy.onnx", help="ONNX model path")
    parser.add_argument("--host", default="127.0.0.1", help="Target ESP32/loopback IP")
    parser.add_argument("--port", type=int, default=9000, help="UDP destination port")
    parser.add_argument("--frames", type=int, default=60, help="Number of frames to stream")
    parser.add_argument("--fps", type=float, default=30.0, help="Target stream rate (FPS)")
    parser.add_argument("--prompt", default="pick up the red cube", help="Language task instruction")
    parser.add_argument("--loopback", action="store_true", help="Start built-in local UDP loopback receiver")
    args = parser.parse_args()

    stats, received = run_realtime_stream(
        onnx_path=args.onnx,
        host=args.host,
        port=args.port,
        frames=args.frames,
        target_fps=args.fps,
        prompt=args.prompt,
        loopback=args.loopback,
    )
    print(
        f"Streamed {stats.frames_sent} frames @ {stats.actual_fps:.2f} FPS "
        f"(target={stats.target_fps:.1f} FPS, mean_dt={stats.mean_interval_ms:.2f} ms) | "
        f"P50 jitter={stats.p50_jitter_ms:.3f} ms | P95 jitter={stats.p95_jitter_ms:.3f} ms | "
        f"max jitter={stats.max_jitter_ms:.3f} ms | invalid={stats.invalid_frames} | "
        f"bytes={stats.total_bytes_sent}"
    )
    if args.loopback:
        print(f"Loopback receiver verified {received}/{stats.frames_sent} Protobuf ArmCommand packets.")


if __name__ == "__main__":
    main()
