"""Scaled dot-product attention and multi-head attention."""
import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute scaled dot-product attention: softmax(q k^T / sqrt(d_k)) v.

    q: (..., Lq, K), k: (..., Lk, K), v: (..., Lk, Kv)
    mask: broadcastable to (..., Lq, Lk); True means "may attend".
    """
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))  # (..., Lq, Lk)
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    weights = F.softmax(scores, dim=-1)
    return weights @ v, weights  # (..., Lq, Kv), (..., Lq, Lk)


class MultiHeadAttention(nn.Module):
    """Multi-head attention with parallel Q, K, V projections."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.h = n_heads
        self.k = d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.last_weights: Optional[torch.Tensor] = None

    def split(self, x: torch.Tensor) -> torch.Tensor:
        """Split (B, L, D) into (B, H, L, K)."""
        B, L, _ = x.shape
        return x.view(B, L, self.h, self.k).transpose(1, 2)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q = self.split(self.w_q(query))  # (B, H, Lq, K)
        k = self.split(self.w_k(key))  # (B, H, Lk, K)
        v = self.split(self.w_v(value))  # (B, H, Lk, K)
        out, weights = attention(q, k, v, mask)  # (B, H, Lq, K)
        self.last_weights = weights.detach()  # (B, H, Lq, Lk)
        B, _, Lq, _ = out.shape
        out = out.transpose(1, 2).contiguous().view(B, Lq, self.h * self.k)  # (B, Lq, D)
        return self.w_o(out)
