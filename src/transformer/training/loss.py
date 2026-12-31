"""Loss functions for Transformer training, including label smoothing."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from transformer.config import TransformerConfig


class LabelSmoothingCrossEntropy(nn.Module):
    """Numerically stable cross-entropy loss with label smoothing.

    Assigns ``1 - smoothing`` probability mass to the target token and
    distributes ``smoothing`` uniformly across the remaining valid (non-PAD)
    vocabulary tokens. Positions where ``targets == ignore_index`` are ignored.
    """

    def __init__(
        self,
        smoothing: float = 0.0,
        ignore_index: int = TransformerConfig.pad_id,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        if not (0.0 <= smoothing < 1.0):
            raise ValueError(f"smoothing must be in [0.0, 1.0), got {smoothing}")
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(f"Unsupported reduction: {reduction}")
        self.smoothing = smoothing
        self.ignore_index = ignore_index
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute label-smoothed cross-entropy.

        Args:
            logits: Shape ``(N, V)`` or ``(..., V)``.
            targets: Shape ``(N,)`` or ``(...)`` matching ``logits.shape[:-1]``.
        """
        vocab_size = logits.size(-1)
        flat_logits = logits.reshape(-1, vocab_size)
        flat_targets = targets.reshape(-1)

        if self.smoothing == 0.0:
            return F.cross_entropy(
                flat_logits,
                flat_targets,
                ignore_index=self.ignore_index,
                reduction=self.reduction,
            )

        non_pad = flat_targets != self.ignore_index
        if not non_pad.any():
            zero = flat_logits.sum() * 0.0
            if self.reduction == "none":
                return torch.zeros_like(flat_targets, dtype=flat_logits.dtype)
            return zero

        valid_logits = flat_logits[non_pad]
        valid_targets = flat_targets[non_pad]
        log_probs = F.log_softmax(valid_logits, dim=-1)

        has_pad_class = 0 <= self.ignore_index < vocab_size
        n_other = vocab_size - 2 if has_pad_class else vocab_size - 1
        smooth_val = self.smoothing / n_other if n_other > 0 else 0.0

        with torch.no_grad():
            target_dist = torch.full_like(log_probs, smooth_val)
            if has_pad_class:
                target_dist[:, self.ignore_index] = 0.0
            target_dist.scatter_(1, valid_targets.unsqueeze(1), 1.0 - self.smoothing)

        per_token = -(target_dist * log_probs).sum(dim=-1)

        if self.reduction == "sum":
            return per_token.sum()
        if self.reduction == "mean":
            return per_token.mean()

        out = torch.zeros_like(flat_targets, dtype=per_token.dtype)
        out[non_pad] = per_token
        return out.reshape(targets.shape)


def build_criterion(
    pad_id: int = TransformerConfig.pad_id,
    label_smoothing: float = 0.0,
    reduction: str = "mean",
) -> nn.Module:
    """Return standard CrossEntropyLoss for smoothing=0.0, else LabelSmoothingCrossEntropy."""
    if label_smoothing == 0.0:
        return nn.CrossEntropyLoss(ignore_index=pad_id, reduction=reduction)
    return LabelSmoothingCrossEntropy(
        smoothing=label_smoothing,
        ignore_index=pad_id,
        reduction=reduction,
    )
