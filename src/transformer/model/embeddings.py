"""Sinusoidal positional encoding and token embedding input layer."""
import math

import torch
import torch.nn as nn


def sinusoidal_encoding(max_len: int, d_model: int) -> torch.Tensor:
    """Compute sinusoidal positional encodings.

    PE[pos, 2i] = sin(pos / 10000^(2i/D)), PE[pos, 2i+1] = cos(same).
    """
    pos = torch.arange(max_len).float().unsqueeze(1)  # (max_len, 1)
    two_i = torch.arange(0, d_model, 2).float()  # (D/2,)
    div = torch.exp(-math.log(10000.0) * two_i / d_model)  # (D/2,)
    pe = torch.zeros(max_len, d_model)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe  # (max_len, D)


class InputLayer(nn.Module):
    """Map token IDs (B, L) to scaled embeddings + positional encodings (B, L, D)."""

    def __init__(self, vocab: int, d_model: int, dropout: float, max_len: int = 64) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, d_model)
        nn.init.normal_(self.embed.weight, std=d_model ** -0.5)
        self.drop = nn.Dropout(dropout)
        self.d_model = d_model
        # A buffer moves with .to(device) and is saved, but is never trained.
        self.register_buffer("pe", sinusoidal_encoding(max_len, d_model))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(ids) * math.sqrt(self.d_model)  # (B, L, D)
        return self.drop(x + self.pe[: ids.size(1)])  # (L, D) broadcasts over B
