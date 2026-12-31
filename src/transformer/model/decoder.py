"""Transformer decoder block."""
from typing import Optional

import torch
import torch.nn as nn

from .attention import MultiHeadAttention
from .feedforward import AddNorm, FeedForward


class DecoderBlock(nn.Module):
    """Single Transformer decoder layer: masked self-attn, cross-attn, feed-forward."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads)
        self.cross_attn = MultiHeadAttention(d_model, n_heads)
        self.ff = FeedForward(d_model, d_ff)
        self.an1 = AddNorm(d_model, dropout)
        self.an2 = AddNorm(d_model, dropout)
        self.an3 = AddNorm(d_model, dropout)

    def forward(
        self,
        y: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor],
        src_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        y = self.an1(y, self.self_attn(y, y, y, tgt_mask))
        y = self.an2(y, self.cross_attn(y, memory, memory, src_mask))
        return self.an3(y, self.ff(y))  # (B, T, D)
