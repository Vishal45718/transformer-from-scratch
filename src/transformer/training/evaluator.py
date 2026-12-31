"""Standalone evaluation utilities kept separate from the training loop."""
from typing import Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from transformer.config import TransformerConfig
from transformer.data.copy_dataset import collate
from transformer.inference.decoding import exact_accuracy


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    val_seqs: Optional[Sequence[Tuple[int, ...]]],
    cfg: TransformerConfig = TransformerConfig(),
    device: Union[str, torch.device] = "cpu",
    batch_size: int = 200,
) -> Dict[str, Optional[float]]:
    """Evaluate validation loss, token-level accuracy, and exact-match accuracy.

    Returns ``None`` for all metrics when ``val_seqs`` is missing or empty.
    """
    if not val_seqs:
        return {
            "val_loss": None,
            "exact_match_acc": None,
            "token_acc": None,
        }

    model.eval()
    criterion = nn.CrossEntropyLoss(ignore_index=cfg.pad_id, reduction="sum")

    total_loss = 0.0
    total_correct_tokens = 0
    total_tokens = 0

    for i in range(0, len(val_seqs), batch_size):
        batch = val_seqs[i : i + batch_size]
        src, tgt_in, tgt_out = collate(
            batch, pad_id=cfg.pad_id, bos_id=cfg.bos_id, eos_id=cfg.eos_id
        )
        src, tgt_in, tgt_out = src.to(device), tgt_in.to(device), tgt_out.to(device)

        logits = model(src, tgt_in)
        total_loss += criterion(
            logits.reshape(-1, cfg.vocab_size), tgt_out.reshape(-1)
        ).item()

        preds = logits.argmax(dim=-1)
        mask = tgt_out != cfg.pad_id
        total_correct_tokens += (preds[mask] == tgt_out[mask]).sum().item()
        total_tokens += mask.sum().item()

    val_loss = total_loss / total_tokens if total_tokens > 0 else None
    token_acc = total_correct_tokens / total_tokens if total_tokens > 0 else None
    exact_match_acc = exact_accuracy(model, val_seqs, cfg=cfg)

    return {
        "val_loss": val_loss,
        "exact_match_acc": exact_match_acc,
        "token_acc": token_acc,
    }
