# AutoQuest v2: Vision-Language-Action Sim-to-Real Manipulation Pipeline

**AutoQuest v2** implements the Python machine learning, simulation rollout filtering, ONNX export, and deterministic 30 FPS Protobuf/UDP streaming stack for our Vision-Language-Action (VLA) robot arm manipulation pipeline.

![AutoQuest Unity Perception Simulation](docs/images/unity_perception_preview.jpg)
*Unity 3D Perception tabletop environment generating domain-randomized RGB observations, object detections, and ground-truth 6-DoF pose logs.*

> **Scope note:** Unity 3D scene simulation, Meta Quest passthrough capture, and ESP32 motor firmware are maintained separately. Everything in this repository runs end-to-end on a standard CPU (using synthetic Unity Perception logs, a lightweight VLA fallback policy, ONNX Runtime, and a built-in UDP loopback receiver) as well as on a single Colab T4 GPU with `lerobot/smolvla_base` + PEFT LoRA.

---

## Pipeline Flowchart

```mermaid
flowchart TD
    A["Unity Perception Logs (RGB + 6-DoF JSON + Prompt)"] --> B["unity_converter.py (LeRobot Action Chunks = 16)"]
    B --> C["splitter.py (Strict 90/10 episode_id Split, Zero Leakage)"]
    C --> D{"Training Environment"}
    D -- "Colab T4 GPU (fp16)" --> E["SmolVLA (lerobot/smolvla_base) + PEFT LoRA (r=16, alpha=32)"]
    D -- "Local CPU (--dry-run)" --> F["LightweightVLAPolicy + LoRALinear Fallback"]
    E --> G["export_onnx.py (ONNX Opset 17 + ORT Parity Check)"]
    F --> G
    G --> H["Candidate 6-DoF + Gripper Chunks (16 x 7)"]
    H --> I["RolloutFilter (Jerk, Table/Workspace Bounds, Grasp Stability)"]
    I -- "Valid / Smoothed Trajectory" --> J["ArmCommand Protobuf Serialization"]
    I -- "Unsafe Rejection" --> K["smooth_and_clamp() Recovery / is_valid Flag"]
    K --> J
    J --> L["DeterministicUDPStreamer (30 FPS / 33.33 ms, P50/P95 Jitter)"]
    L --> M["ESP32 Robot Arm Controller (or --loopback Receiver)"]
```

---

## Repository Layout

```text
AutoQuest/
├── autoquest/
│   ├── __init__.py
│   ├── config.py                 # Dataclasses for dataset, LoRA, rollout filter, and 30 FPS UDP config
│   ├── data/
│   │   ├── unity_converter.py    # Unity Perception RGB + 6-DoF JSON -> LeRobot chunks (size=16)
│   │   └── splitter.py           # Strict episode_id 90/10 splitter with zero-overlap assertion
│   ├── policy/
│   │   ├── smolvla_lora.py       # SmolVLA (lerobot/smolvla_base) + PEFT LoRA + CPU fallback policy
│   │   └── rollout_filter.py     # Scores jerk smoothness, table/workspace bounds, grasp stability
│   └── control/
│       ├── arm_command.proto     # Protobuf schema for 6-DoF + gripper + validity commands
│       ├── arm_command_pb2.py    # Pure-Python descriptor-backed Protobuf module (no protoc CLI needed)
│       └── udp_streamer.py       # 30 FPS UDP streamer with P50/P95 jitter telemetry & loopback receiver
├── docs/
│   └── images/
│       └── unity_perception_preview.jpg
├── scripts/
│   ├── generate_mock_unity_logs.py
│   ├── convert_unity_episodes.py
│   ├── train_smolvla_lora.py
│   ├── export_onnx.py
│   ├── eval_rollout_filter.py
│   └── run_realtime_udp.py
├── tests/
│   ├── conftest.py
│   ├── test_pipeline_smoke.py
│   ├── test_rollout_filter.py
│   ├── test_splitter.py
│   └── test_udp_proto.py
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## Setup

```bash
pip install -r requirements.txt
```

For local CPU verification without downloading `lerobot` weights, `torch`, `onnx`, `onnxruntime`, `protobuf`, `numpy`, `opencv-python`, and `pytest` are sufficient (`train_smolvla_lora.py --dry-run` automatically uses the lightweight fallback policy).

---

## End-to-End Local CPU Workflow

1. **Generate mock Unity Perception episodes** (randomized object spawns, lighting, and prompts):
   ```bash
   python scripts/generate_mock_unity_logs.py --out-dir data/raw_unity_logs --episodes 20 --frames 24
   ```

2. **Convert to LeRobot format & create leak-free 90/10 episode splits**:
   ```bash
   python scripts/convert_unity_episodes.py --raw-dir data/raw_unity_logs --out-dir data/processed
   ```

3. **Run local CPU training dry-run** (uses `LightweightVLAPolicy` with rank-16 LoRA adapters):
   ```bash
   python scripts/train_smolvla_lora.py --data-dir data/processed --out-dir checkpoints/smolvla_lora --dry-run
   ```

4. **Export to ONNX and verify numerical parity against PyTorch**:
   ```bash
   python scripts/export_onnx.py --checkpoint checkpoints/smolvla_lora/policy.pt --onnx-out checkpoints/smolvla_lora/policy.onnx
   ```

5. **Evaluate rollout filtering on held-out unseen scenes**:
   ```bash
   python scripts/eval_rollout_filter.py --checkpoint checkpoints/smolvla_lora/policy.pt --data-dir data/processed --num-scenes 16
   ```

6. **Run real-time ONNX + RolloutFilter + 30 FPS UDP loopback streaming**:
   ```bash
   python scripts/run_realtime_udp.py --loopback --frames 60
   ```

---

## Single-GPU Colab T4 Training (`fp16` LoRA)

When `lerobot`, `peft`, and a CUDA GPU (e.g. Google Colab T4) are available, omit `--dry-run` to load `lerobot/smolvla_base` wrapped with PEFT LoRA (`r=16`, `lora_alpha=32`, targeting `q_proj, k_proj, v_proj, o_proj`) using `torch.amp.autocast('cuda', dtype=torch.float16)`:

```bash
python scripts/train_smolvla_lora.py --data-dir data/processed --out-dir checkpoints/smolvla_lora --epochs 3 --batch-size 8
```

---

## UDP / Protobuf Protocol

Packets are serialized using `autoquest/control/arm_command.proto` (`autoquest.control.ArmCommand`) and transmitted over UDP at `30.0 FPS` (`33.33 ms` target period):

| Field | Protobuf Type | Number | Description |
|---|---|---|---|
| `seq_id` | `uint64` | 1 | Monotonic packet sequence number |
| `timestamp_ms` | `uint64` | 2 | Sender wall-clock timestamp (ms) |
| `x`, `y`, `z` | `float` | 3–5 | Target end-effector position (meters) |
| `roll`, `pitch`, `yaw` | `float` | 6–8 | Target end-effector orientation (radians) |
| `gripper` | `float` | 9 | Normalized gripper closure `[0.0, 1.0]` |
| `is_valid` | `bool` | 10 | `false` if rollout filter flagged trajectory unsafe |

`arm_command_pb2.py` constructs the exact proto3 descriptor via `google.protobuf.descriptor_pb2`, so it works out of the box without requiring the `protoc` CLI binary. If `protoc` is installed, regenerating from `.proto` produces wire-identical messages.

---

## Testing

```bash
pytest tests/ -v
```
