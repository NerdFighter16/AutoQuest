"""Deterministic 30 FPS (33.33 ms) UDP Protobuf packet streamer and loopback receiver."""

from __future__ import annotations

import contextlib
import ctypes
import socket
import sys
import threading
import time
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

import numpy as np

from autoquest.config import UDPStreamConfig
from autoquest.control.arm_command_pb2 import ArmCommand


@dataclass(slots=True)
class TelemetryStats:
    """Timing and packet telemetry collected over a UDP streaming run."""

    frames_sent: int
    target_fps: float
    actual_fps: float
    mean_interval_ms: float
    p50_jitter_ms: float
    p95_jitter_ms: float
    max_jitter_ms: float
    invalid_frames: int
    total_bytes_sent: int


@contextlib.contextmanager
def _high_res_timer():
    """Request 1 ms system timer resolution on Windows for tight sleep pacing."""
    winmm = None
    if sys.platform == "win32":
        try:
            winmm = ctypes.windll.winmm
            winmm.timeBeginPeriod(1)
        except Exception:
            winmm = None
    try:
        yield
    finally:
        if winmm is not None:
            try:
                winmm.timeEndPeriod(1)
            except Exception:
                pass


class LoopbackUDPReceiver:
    """Thread-safe UDP receiver that decodes incoming `ArmCommand` Protobuf packets."""

    def __init__(self, host: str = "127.0.0.1", port: int = 9000, buffer_size: int = 1024) -> None:
        self.host = host
        self.port = port
        self.buffer_size = buffer_size
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._commands: list[ArmCommand] = []
        self._rx_timestamps: list[float] = []

    def start(self) -> int:
        """Bind UDP socket and begin receiving in a background thread; returns bound port."""
        if self._sock is not None:
            return self.port
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind((self.host, self.port))
        self._sock.settimeout(0.05)
        self.port = int(self._sock.getsockname()[1])
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._recv_loop, daemon=True)
        self._thread.start()
        return self.port

    def _recv_loop(self) -> None:
        assert self._sock is not None
        while not self._stop_event.is_set():
            try:
                payload, _ = self._sock.recvfrom(self.buffer_size)
            except socket.timeout:
                continue
            except OSError:
                break
            cmd = ArmCommand()
            cmd.ParseFromString(payload)
            now = time.perf_counter()
            with self._lock:
                self._commands.append(cmd)
                self._rx_timestamps.append(now)

    @property
    def commands(self) -> list[ArmCommand]:
        """Snapshot of decoded `ArmCommand` messages received so far."""
        with self._lock:
            return list(self._commands)

    @property
    def rx_timestamps(self) -> list[float]:
        """Snapshot of receive `perf_counter` timestamps."""
        with self._lock:
            return list(self._rx_timestamps)

    def stop(self) -> None:
        """Stop the receiver loop and close the UDP socket."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None

    def __enter__(self) -> "LoopbackUDPReceiver":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()


class DeterministicUDPStreamer:
    """Paces and streams 6-DoF + gripper commands as Protobuf datagrams at 30 FPS."""

    def __init__(self, cfg: UDPStreamConfig | None = None) -> None:
        self.cfg = cfg or UDPStreamConfig()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._seq_id = 0

    def close(self) -> None:
        """Close the underlying UDP socket."""
        try:
            self._sock.close()
        except OSError:
            pass

    def __enter__(self) -> "DeterministicUDPStreamer":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def build_packet(self, action: Sequence[float] | np.ndarray, is_valid: bool = True) -> bytes:
        """Encode a 7-element `(x, y, z, roll, pitch, yaw, gripper)` command into Protobuf bytes."""
        if len(action) != 7:
            raise ValueError(f"Expected 7-DoF+gripper action vector, got length {len(action)}")
        self._seq_id += 1
        cmd = ArmCommand(
            seq_id=self._seq_id,
            timestamp_ms=int(time.time() * 1000.0),
            x=float(action[0]),
            y=float(action[1]),
            z=float(action[2]),
            roll=float(action[3]),
            pitch=float(action[4]),
            yaw=float(action[5]),
            gripper=float(action[6]),
            is_valid=bool(is_valid),
        )
        return cmd.SerializeToString()

    def send_once(self, action: Sequence[float] | np.ndarray, is_valid: bool = True) -> int:
        """Serialize and transmit a single UDP packet; returns byte count."""
        payload = self.build_packet(action, is_valid=is_valid)
        if len(payload) > self.cfg.max_packet_bytes:
            raise ValueError(f"Packet size {len(payload)} exceeds max_packet_bytes={self.cfg.max_packet_bytes}")
        return self._sock.sendto(payload, (self.cfg.host, self.cfg.port))

    def stream(
        self,
        action_provider: Iterable[tuple[Sequence[float] | np.ndarray, bool]]
        | Callable[[int], tuple[Sequence[float] | np.ndarray, bool]],
        num_frames: int | None = None,
    ) -> TelemetryStats:
        """Stream packets at `cfg.target_fps` with deterministic deadline pacing."""
        interval_s = self.cfg.frame_interval_s
        send_times: list[float] = []
        invalid_frames = 0
        total_bytes = 0

        if callable(action_provider):
            if num_frames is None or num_frames <= 0:
                raise ValueError("num_frames must be positive when action_provider is a callable")
            items: Iterable[tuple[Sequence[float] | np.ndarray, bool]] = (
                action_provider(i) for i in range(num_frames)
            )
        else:
            items = action_provider

        with _high_res_timer():
            next_deadline = time.perf_counter()
            for idx, (action, is_valid) in enumerate(items):
                if num_frames is not None and idx >= num_frames:
                    break
                now = time.perf_counter()
                remaining = next_deadline - now
                if remaining > 0.0025:
                    time.sleep(remaining - 0.0015)
                while time.perf_counter() < next_deadline:
                    pass

                sent_at = time.perf_counter()
                total_bytes += self.send_once(action, is_valid=is_valid)
                send_times.append(sent_at)
                if not is_valid:
                    invalid_frames += 1

                next_deadline += interval_s
                if next_deadline < sent_at - interval_s:
                    # Resync deadline if OS stalled for >1 full frame
                    next_deadline = sent_at + interval_s

        return self._compute_telemetry(send_times, invalid_frames, total_bytes, interval_s)

    def _compute_telemetry(
        self,
        send_times: list[float],
        invalid_frames: int,
        total_bytes: int,
        target_interval_s: float,
    ) -> TelemetryStats:
        frames_sent = len(send_times)
        if frames_sent < 2:
            return TelemetryStats(
                frames_sent=frames_sent,
                target_fps=self.cfg.target_fps,
                actual_fps=self.cfg.target_fps if frames_sent == 1 else 0.0,
                mean_interval_ms=target_interval_s * 1000.0,
                p50_jitter_ms=0.0,
                p95_jitter_ms=0.0,
                max_jitter_ms=0.0,
                invalid_frames=invalid_frames,
                total_bytes_sent=total_bytes,
            )

        deltas_s = np.diff(np.asarray(send_times, dtype=np.float64))
        jitter_ms = np.abs(deltas_s - target_interval_s) * 1000.0
        mean_interval_ms = float(np.mean(deltas_s) * 1000.0)
        actual_fps = float(1.0 / np.mean(deltas_s)) if np.mean(deltas_s) > 0 else 0.0
        return TelemetryStats(
            frames_sent=frames_sent,
            target_fps=self.cfg.target_fps,
            actual_fps=actual_fps,
            mean_interval_ms=mean_interval_ms,
            p50_jitter_ms=float(np.percentile(jitter_ms, 50)),
            p95_jitter_ms=float(np.percentile(jitter_ms, 95)),
            max_jitter_ms=float(np.max(jitter_ms)),
            invalid_frames=invalid_frames,
            total_bytes_sent=total_bytes,
        )
