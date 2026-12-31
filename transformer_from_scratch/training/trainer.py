"""Training loop for the Transformer copy task with checkpointing."""
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import TransformerConfig
from inference.decoding import exact_accuracy
from .checkpoint import resume_training, save_best_checkpoint, save_checkpoint
from .scheduler import noam_scheduler


def train_model(
    model: nn.Module,
    loader: DataLoader,
    test_seqs: Sequence[Tuple[int, ...]],
    cfg: TransformerConfig = TransformerConfig(),
    checkpoint_dir: Union[str, Path] = "checkpoints",
    resume_path: Optional[Union[str, Path]] = None,
    device: Union[str, torch.device] = "cpu",
) -> None:
    """Train the Transformer with teacher forcing, Adam, Noam LR, and checkpointing."""
    criterion = nn.CrossEntropyLoss(ignore_index=cfg.pad_id)
    opt = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
    sched = noam_scheduler(opt, cfg.d_model, cfg.warmup_steps)

    start_epoch = 1
    step = 0
    best_acc = -1.0

    if resume_path is not None:
        start_epoch, step, best_acc = resume_training(
            resume_path, model=model, optimizer=opt, scheduler=sched, device=device
        )
        print(f"Resumed from {resume_path} at epoch {start_epoch}, step {step}")

    print()
    for epoch in range(start_epoch, cfg.epochs + 1):
        model.train()
        last_loss = 0.0
        for src, tgt_in, tgt_out in loader:
            src, tgt_in, tgt_out = src.to(device), tgt_in.to(device), tgt_out.to(device)
            logits = model(src, tgt_in)  # teacher forcing
            loss = criterion(logits.reshape(-1, cfg.vocab_size), tgt_out.reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            sched.step()
            step += 1
            last_loss = loss.item()
            if step % 250 == 0:
                print(f"epoch {epoch}  step {step:5d}  loss {last_loss:.4f}")

        acc = exact_accuracy(model, test_seqs, cfg=cfg)
        print(f"== epoch {epoch}: exact-match accuracy on unseen sequences {acc:.1%}")

        save_checkpoint(
            Path(checkpoint_dir) / "last.pt",
            model=model,
            optimizer=opt,
            scheduler=sched,
            epoch=epoch,
            step=step,
            loss=last_loss,
            val_acc=acc,
            cfg=cfg,
        )
        best_acc, is_best = save_best_checkpoint(
            checkpoint_dir,
            model=model,
            optimizer=opt,
            scheduler=sched,
            epoch=epoch,
            step=step,
            loss=last_loss,
            val_acc=acc,
            best_acc=best_acc,
            cfg=cfg,
        )
        if is_best:
            print(f"   Saved new best checkpoint ({acc:.1%})")

        if acc >= cfg.target_acc:
            break
