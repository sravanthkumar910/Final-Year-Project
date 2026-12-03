"""
Central training configuration, read from environment variables so
experiments are reproducible and don't require code edits (Section 40).
"""
import os
from dataclasses import dataclass


@dataclass
class TrainingConfig:
    learning_rate: float = float(os.getenv("LEARNING_RATE", "1e-4"))
    batch_size: int = int(os.getenv("BATCH_SIZE", "16"))
    epochs: int = int(os.getenv("EPOCHS", "20"))
    embedding_dim: int = int(os.getenv("COMMON_EMBEDDING_DIM", "512"))
    dropout: float = float(os.getenv("DROPOUT", "0.1"))
    weight_decay: float = float(os.getenv("WEIGHT_DECAY", "1e-4"))
    freeze_encoders: bool = os.getenv("FREEZE_ENCODERS", "true").lower() == "true"
    seed: int = int(os.getenv("SEED", "42"))
    checkpoint_dir: str = os.getenv("MODEL_CACHE_DIR", "./models/checkpoints")


DEFAULT_CONFIG = TrainingConfig()
