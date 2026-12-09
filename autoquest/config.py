"""Configuration dataclasses for AutoQuest v2."""

from dataclasses import dataclass, field


@dataclass(slots=True)
class DatasetConfig:
    """Configuration for Unity Perception ingestion and LeRobot conversion."""

    raw_dir: str = "data/raw_unity_logs"
    processed_dir: str = "data/processed"
    image_size: tuple[int, int] = (224, 224)
    action_chunk_size: int = 16
    action_dim: int = 7  # [x, y, z, roll, pitch, yaw, gripper]
    val_ratio: float = 0.10
    seed: int = 42
    fps: int = 30


@dataclass(slots=True)
class LoRAConfig:
    """Configuration for SmolVLA LoRA fine-tuning and lightweight CPU fallback."""

    model_id: str = "lerobot/smolvla_base"
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    use_fp16: bool = True
    batch_size: int = 8
    grad_accum_steps: int = 4
    learning_rate: float = 1e-4
    weight_decay: float = 1e-2
    num_epochs: int = 3
    max_text_len: int = 32
    vocab_size: int = 256
    hidden_dim: int = 128
    checkpoint_dir: str = "checkpoints/smolvla_lora"


@dataclass(slots=True)
class RolloutFilterConfig:
    """Thresholds for filtering candidate 6-DoF action chunks."""

    dt: float = 1.0 / 30.0
    x_bounds: tuple[float, float] = (0.15, 0.75)
    y_bounds: tuple[float, float] = (-0.40, 0.40)
    z_bounds: tuple[float, float] = (0.02, 0.65)
    table_z: float = 0.02
    roll_bounds: tuple[float, float] = (-1.5708, 1.5708)
    pitch_bounds: tuple[float, float] = (-1.5708, 1.5708)
    yaw_bounds: tuple[float, float] = (-3.1416, 3.1416)
    gripper_bounds: tuple[float, float] = (0.0, 1.0)
    max_linear_step: float = 0.08
    max_angular_step: float = 0.35
    max_linear_jerk: float = 45.0
    max_angular_jerk: float = 180.0
    max_gripper_chatter: float = 0.45
    min_grasp_stability: float = 0.55
    min_overall_score: float = 0.60


@dataclass(slots=True)
class UDPStreamConfig:
    """Configuration for deterministic 30 FPS UDP Protobuf streaming to ESP32."""

    host: str = "127.0.0.1"
    port: int = 9000
    target_fps: float = 30.0
    socket_timeout_s: float = 0.25
    max_packet_bytes: int = 512

    @property
    def frame_interval_s(self) -> float:
        """Target period in seconds between consecutive UDP frames."""
        return 1.0 / self.target_fps


@dataclass(slots=True)
class AutoQuestConfig:
    """Top-level configuration aggregating all AutoQuest v2 subsystems."""

    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    rollout_filter: RolloutFilterConfig = field(default_factory=RolloutFilterConfig)
    udp: UDPStreamConfig = field(default_factory=UDPStreamConfig)
