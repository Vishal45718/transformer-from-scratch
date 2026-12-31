"""Training loop for the Transformer copy task."""
from typing import Sequence, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import TransformerConfig
from inference.decoding import exact_accuracy
from .scheduler import noam_scheduler


def train_model(
    model: nn.Module,
    loader: DataLoader,
    test_seqs: Sequence[Tuple[int, ...]],
    cfg: TransformerConfig = TransformerConfig(),
) -> None:
    """Train the Transformer with teacher forcing, Adam, and Noam LR schedule."""
    criterion = nn.CrossEntropyLoss(ignore_index=cfg.pad_id)
    opt = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
    sched = noam_scheduler(opt, cfg.d_model, cfg.warmup_steps)

    step = 0
    print()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        for src, tgt_in, tgt_out in loader:
            logits = model(src, tgt_in)  # teacher forcing
            loss = criterion(logits.reshape(-1, cfg.vocab_size), tgt_out.reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            sched.step()
            step += 1
            if step % 250 == 0:
                print(f"epoch {epoch}  step {step:5d}  loss {loss.item():.4f}")
        acc = exact_accuracy(model, test_seqs, cfg=cfg)
        print(f"== epoch {epoch}: exact-match accuracy on unseen sequences {acc:.1%}")
        if acc >= cfg.target_acc:
            break
