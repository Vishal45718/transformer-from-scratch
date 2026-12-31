"""Training loop for the Transformer copy task with checkpointing and metrics."""
import time
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from transformer.config import TransformerConfig
from .checkpoint import resume_training, save_best_checkpoint, save_checkpoint
from .evaluator import evaluate_model
from .loss import build_criterion
from .metrics import MetricsLogger
from .plotting import plot_metrics
from .scheduler import noam_scheduler


def train_model(
    model: nn.Module,
    loader: DataLoader,
    test_seqs: Optional[Sequence[Tuple[int, ...]]],
    cfg: TransformerConfig = TransformerConfig(),
    checkpoint_dir: Union[str, Path] = "checkpoints",
    log_dir: Union[str, Path] = "logs",
    resume_path: Optional[Union[str, Path]] = None,
    device: Union[str, torch.device] = "cpu",
    generate_plots: bool = True,
) -> None:
    """Train the Transformer with teacher forcing, Adam, Noam LR, and logging."""
    criterion = build_criterion(pad_id=cfg.pad_id, label_smoothing=cfg.label_smoothing)
    opt = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
    sched = noam_scheduler(opt, cfg.d_model, cfg.warmup_steps)
    logger = MetricsLogger(log_dir=log_dir)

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
        t0 = time.perf_counter()
        model.train()
        loss_sum = 0.0
        grad_norm_sum = 0.0
        num_batches = 0
        last_loss = 0.0
        last_lr = opt.param_groups[0]["lr"]

        for src, tgt_in, tgt_out in loader:
            src, tgt_in, tgt_out = src.to(device), tgt_in.to(device), tgt_out.to(device)
            logits = model(src, tgt_in)  # teacher forcing
            loss = criterion(logits.reshape(-1, cfg.vocab_size), tgt_out.reshape(-1))
            opt.zero_grad()
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item()
            opt.step()
            sched.step()
            step += 1

            last_loss = loss.item()
            last_lr = opt.param_groups[0]["lr"]
            loss_sum += last_loss
            grad_norm_sum += grad_norm
            num_batches += 1

            logger.log_step(
                step=step,
                epoch=epoch,
                train_loss=last_loss,
                lr=last_lr,
                grad_norm=grad_norm,
            )

            if step % 250 == 0:
                print(
                    f"epoch {epoch}  step {step:5d}  loss {last_loss:.4f}  "
                    f"lr {last_lr:.2e}  grad_norm {grad_norm:.4f}"
                )

        epoch_time = time.perf_counter() - t0
        avg_train_loss = loss_sum / num_batches if num_batches > 0 else 0.0
        avg_grad_norm = grad_norm_sum / num_batches if num_batches > 0 else 0.0

        metrics = evaluate_model(model, test_seqs, cfg=cfg, device=device)
        val_loss = metrics["val_loss"]
        exact_acc = metrics["exact_match_acc"]
        token_acc = metrics["token_acc"]

        logger.log_epoch(
            epoch=epoch,
            train_loss=avg_train_loss,
            val_loss=val_loss,
            exact_match_acc=exact_acc,
            token_acc=token_acc,
            epoch_time_sec=epoch_time,
            lr=last_lr,
            grad_norm=avg_grad_norm,
        )

        if exact_acc is not None:
            print(
                f"== epoch {epoch} ({epoch_time:.1f}s): "
                f"train_loss {avg_train_loss:.4f}  val_loss {val_loss:.4f}  "
                f"token_acc {token_acc:.1%}  exact_acc {exact_acc:.1%}"
            )
        else:
            print(
                f"== epoch {epoch} ({epoch_time:.1f}s): "
                f"train_loss {avg_train_loss:.4f}  (no validation data)"
            )

        save_checkpoint(
            Path(checkpoint_dir) / "last.pt",
            model=model,
            optimizer=opt,
            scheduler=sched,
            epoch=epoch,
            step=step,
            loss=last_loss,
            val_acc=exact_acc if exact_acc is not None else -1.0,
            cfg=cfg,
        )
        if exact_acc is not None:
            best_acc, is_best = save_best_checkpoint(
                checkpoint_dir,
                model=model,
                optimizer=opt,
                scheduler=sched,
                epoch=epoch,
                step=step,
                loss=last_loss,
                val_acc=exact_acc,
                best_acc=best_acc,
                cfg=cfg,
            )
            if is_best:
                print(f"   Saved new best checkpoint ({exact_acc:.1%})")

            if exact_acc >= cfg.target_acc:
                break

    if generate_plots:
        saved_plots = plot_metrics(log_dir=log_dir)
        print(f"\nSaved {len(saved_plots)} plots to {Path(log_dir) / 'plots'}")
