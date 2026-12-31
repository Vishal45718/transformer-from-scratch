"""Position-wise feed-forward network and residual + layer normalization."""
import torch
import torch.nn as nn


class FeedForward(nn.Module):
    """FFN(x) = max(0, x W1 + b1) W2 + b2, applied to each position separately."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AddNorm(nn.Module):
    """LayerNorm(x + Dropout(sublayer_output)), the paper's post-norm form."""

    def __init__(self, d_model: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, sub_out: torch.Tensor) -> torch.Tensor:
        return self.norm(x + self.drop(sub_out))
