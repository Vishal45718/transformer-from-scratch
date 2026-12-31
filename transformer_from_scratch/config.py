"""Centralized configuration and hyperparameters for the Transformer copy task."""
from dataclasses import dataclass


@dataclass(frozen=True)
class TransformerConfig:
    """Hyperparameters and special token IDs matching the baseline implementation."""

    # Vocabulary & special tokens
    pad_id: int = 10
    bos_id: int = 11
    eos_id: int = 12
    vocab_size: int = 13

    # Sequence lengths
    min_len: int = 3
    max_len: int = 10
    max_pe_len: int = 64

    # Model architecture
    d_model: int = 64
    n_heads: int = 4
    d_ff: int = 128
    n_layers: int = 2
    dropout: float = 0.0

    # Training & optimization
    n_train: int = 40000
    n_test: int = 1000
    batch_size: int = 64
    epochs: int = 8
    warmup_steps: int = 400
    grad_clip: float = 1.0
    label_smoothing: float = 0.0
    target_acc: float = 0.999
    data_seed: int = 0
    train_seed: int = 42
