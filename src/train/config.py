"""Training run configuration; defaults are the preregistered values."""

from typing import Literal

from src.common.config import StrictConfig


class LoraSettings(StrictConfig):
    rank: int = 64
    alpha: int = 128
    dropout: float = 0.0
    target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )


class OptimSettings(StrictConfig):
    learning_rate: float
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    weight_decay: float = 0.0
    clip_norm: float = 1.0
    warmup_ratio: float = 0.05


class TrainConfig(StrictConfig):
    run_id: str
    model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    model_revision: str | None = None
    method: Literal["full", "lora"]
    train_data: str
    validation_data: str
    seed: int
    optim: OptimSettings
    lora: LoraSettings = LoraSettings()
    epochs: int = 4
    batch_size: int = 8
    max_length: int = 16384
    # Memory knobs: they change speed and peak memory, not the mathematics.
    micro_batch_tokens: int = 16384
    loss_chunk_size: int = 1024
    attention: Literal["flash_attention_2", "sdpa", "eager"] = "flash_attention_2"
    packing: bool = True
    gradient_checkpointing: bool = True
    # Stop early (learning rate pilots keep the schedule of the full run).
    stop_after_steps: int | None = None
    checkpoint_minutes: float = 25.0
    validate_every: int = 250
