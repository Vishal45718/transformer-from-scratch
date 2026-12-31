"""CSV metrics logging for training and evaluation."""
import csv
from pathlib import Path
from typing import Optional, Union


EPOCH_FIELDS = [
    "epoch",
    "train_loss",
    "val_loss",
    "exact_match_acc",
    "token_acc",
    "epoch_time_sec",
    "lr",
    "grad_norm",
]

STEP_FIELDS = [
    "step",
    "epoch",
    "train_loss",
    "lr",
    "grad_norm",
]


def _fmt(val: Optional[float]) -> str:
    return "" if val is None else f"{val:.6f}"


class MetricsLogger:
    """Writes per-step and per-epoch training/evaluation metrics to CSV files."""

    def __init__(self, log_dir: Union[str, Path] = "logs") -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.epoch_csv = self.log_dir / "epoch_metrics.csv"
        self.step_csv = self.log_dir / "step_metrics.csv"

        if not self.epoch_csv.exists():
            with self.epoch_csv.open("w", newline="") as f:
                csv.writer(f).writerow(EPOCH_FIELDS)
        if not self.step_csv.exists():
            with self.step_csv.open("w", newline="") as f:
                csv.writer(f).writerow(STEP_FIELDS)

    def log_step(
        self,
        step: int,
        epoch: int,
        train_loss: float,
        lr: float,
        grad_norm: float,
    ) -> None:
        """Append one optimizer step's metrics."""
        with self.step_csv.open("a", newline="") as f:
            csv.writer(f).writerow([
                step,
                epoch,
                _fmt(train_loss),
                _fmt(lr),
                _fmt(grad_norm),
            ])

    def log_epoch(
        self,
        epoch: int,
        train_loss: float,
        val_loss: Optional[float],
        exact_match_acc: Optional[float],
        token_acc: Optional[float],
        epoch_time_sec: float,
        lr: float,
        grad_norm: float,
    ) -> None:
        """Append one epoch's summary metrics."""
        with self.epoch_csv.open("a", newline="") as f:
            csv.writer(f).writerow([
                epoch,
                _fmt(train_loss),
                _fmt(val_loss),
                _fmt(exact_match_acc),
                _fmt(token_acc),
                _fmt(epoch_time_sec),
                _fmt(lr),
                _fmt(grad_norm),
            ])
