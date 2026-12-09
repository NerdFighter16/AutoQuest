"""Tests for ArmCommand Protobuf round-trip and 30 FPS UDP loopback streaming."""

from __future__ import annotations

import time

import numpy as np
import pytest

from autoquest.config import UDPStreamConfig
from autoquest.control.arm_command_pb2 import ArmCommand
from autoquest.control.udp_streamer import DeterministicUDPStreamer, LoopbackUDPReceiver


def test_arm_command_protobuf_round_trip() -> None:
    cmd = ArmCommand(
        seq_id=42,
        timestamp_ms=1700000000123,
        x=0.42,
        y=-0.12,
        z=0.28,
        roll=0.05,
        pitch=0.31,
        yaw=-0.45,
        gripper=0.85,
        is_valid=True,
    )
    raw = cmd.SerializeToString()
    assert isinstance(raw, bytes) and len(raw) > 0

    decoded = ArmCommand()
    decoded.ParseFromString(raw)

    assert decoded.seq_id == 42
    assert decoded.timestamp_ms == 1700000000123
    assert decoded.x == pytest.approx(0.42, abs=1e-6)
    assert decoded.y == pytest.approx(-0.12, abs=1e-6)
    assert decoded.z == pytest.approx(0.28, abs=1e-6)
    assert decoded.roll == pytest.approx(0.05, abs=1e-6)
    assert decoded.pitch == pytest.approx(0.31, abs=1e-6)
    assert decoded.yaw == pytest.approx(-0.45, abs=1e-6)
    assert decoded.gripper == pytest.approx(0.85, abs=1e-6)
    assert decoded.is_valid is True


def test_udp_30fps_loopback_pacing_and_packets() -> None:
    num_frames = 15
    with LoopbackUDPReceiver(host="127.0.0.1", port=0) as receiver:
        cfg = UDPStreamConfig(host="127.0.0.1", port=receiver.port, target_fps=30.0)
        with DeterministicUDPStreamer(cfg) as streamer:
            def action_fn(i: int) -> tuple[np.ndarray, bool]:
                vec = np.array([0.35 + 0.005 * i, 0.0, 0.25, 0.0, 0.2, 0.0, 0.5], dtype=np.float32)
                return vec, (i != 7)

            stats = streamer.stream(action_fn, num_frames=num_frames)

        deadline = time.perf_counter() + 0.25
        while len(receiver.commands) < num_frames and time.perf_counter() < deadline:
            time.sleep(0.005)
        received = receiver.commands

    assert stats.frames_sent == num_frames
    assert stats.invalid_frames == 1
    assert 26.0 <= stats.actual_fps <= 34.0
    assert stats.p95_jitter_ms < 5.0
    assert len(received) == num_frames
    assert [c.seq_id for c in received] == list(range(1, num_frames + 1))
    assert received[7].is_valid is False
    assert received[0].is_valid is True
    assert received[-1].x == pytest.approx(0.35 + 0.005 * (num_frames - 1), abs=1e-5)
