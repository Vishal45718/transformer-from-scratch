"""Transformer encoder block."""
from typing import Optional

import torch
import torch.nn as nn

from .attention import MultiHeadAttention
from .feedforward import AddNorm, FeedForward


class EncoderBlock(nn.Module):
    """Single Transformer encoder layer: self-attention + feed-forward."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads)
        self.ff = FeedForward(d_model, d_ff)
        self.an1 = AddNorm(d_model, dropout)
        self.an2 = AddNorm(d_model, dropout)

    def forward(self, x: torch.Tensor, src_mask: Optional[torch.Tensor]) -> torch.Tensor:
        x = self.an1(x, self.self_attn(x, x, x, src_mask))
        return self.an2(x, self.ff(x))  # (B, S, D)
