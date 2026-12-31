"""Configuration for the decoder-only GPT-style Transformer."""
from dataclasses import dataclass


@dataclass(frozen=True)
class GPTConfig:
    """Hyperparameters for the educational GPT language model."""

    # Model architecture
    vocab_size: int = 128
    block_size: int = 64  # Maximum context window length
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 3
    d_ff: int = 256  # Standard GPT uses 4 * d_model
    dropout: float = 0.1
    bias: bool = True

    # Training hyperparameters
    batch_size: int = 32
    max_steps: int = 300
    eval_interval: int = 50
    learning_rate: float = 3e-3
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    seed: int = 42
