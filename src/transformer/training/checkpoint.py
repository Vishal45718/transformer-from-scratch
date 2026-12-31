"""Safe model checkpointing and training resumption utilities."""
import dataclasses
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn

from transformer.config import TransformerConfig


def save_checkpoint(
    path: Union[str, Path],
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    step: int,
    loss: float,
    val_acc: float,
    cfg: TransformerConfig,
) -> Path:
    """Atomically save a training checkpoint using state_dicts only."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")

    payload: Dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "epoch": epoch,
        "step": step,
        "loss": float(loss),
        "val_acc": float(val_acc),
        "config": dataclasses.asdict(cfg),
    }
    torch.save(payload, tmp_path)
    os.replace(tmp_path, target)
    return target


def load_checkpoint(
    path: Union[str, Path],
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
    device: Union[str, torch.device] = "cpu",
) -> Dict[str, Any]:
    """Load a checkpoint onto CPU or CUDA and restore state_dicts."""
    ckpt = torch.load(Path(path), map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    return ckpt


def save_best_checkpoint(
    checkpoint_dir: Union[str, Path],
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    step: int,
    loss: float,
    val_acc: float,
    best_acc: float,
    cfg: TransformerConfig,
) -> Tuple[float, bool]:
    """Save best.pt if val_acc improves over best_acc. Returns (new_best_acc, saved)."""
    if val_acc > best_acc:
        save_checkpoint(
            Path(checkpoint_dir) / "best.pt",
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            step=step,
            loss=loss,
            val_acc=val_acc,
            cfg=cfg,
        )
        return val_acc, True
    return best_acc, False


def resume_training(
    path: Union[str, Path],
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    device: Union[str, torch.device] = "cpu",
) -> Tuple[int, int, float]:
    """Restore training state from a checkpoint.

    Returns (start_epoch, global_step, best_acc).
    """
    ckpt = load_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
    )
    start_epoch = int(ckpt["epoch"]) + 1
    global_step = int(ckpt["step"])
    best_acc = float(ckpt.get("val_acc", 0.0))
    return start_epoch, global_step, best_acc
