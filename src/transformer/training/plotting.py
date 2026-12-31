"""Matplotlib plotting utilities for training and evaluation CSV metrics."""
import csv
from pathlib import Path
from typing import Dict, List, Optional, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _read_csv(path: Path) -> Dict[str, List[Optional[float]]]:
    data: Dict[str, List[Optional[float]]] = {}
    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for field in reader.fieldnames or []:
            data[field] = []
        for row in reader:
            for k, v in row.items():
                data[k].append(float(v) if v not in (None, "") else None)
    return data


def _filter_xy(
    xs: List[Optional[float]], ys: List[Optional[float]]
) -> tuple[List[float], List[float]]:
    out_x: List[float] = []
    out_y: List[float] = []
    for x, y in zip(xs, ys):
        if x is not None and y is not None:
            out_x.append(x)
            out_y.append(y)
    return out_x, out_y


def plot_metrics(
    log_dir: Union[str, Path] = "logs",
    output_dir: Optional[Union[str, Path]] = None,
) -> List[Path]:
    """Generate training/evaluation plots from CSV logs in ``log_dir``."""
    log_path = Path(log_dir)
    out_path = Path(output_dir) if output_dir is not None else log_path / "plots"
    out_path.mkdir(parents=True, exist_ok=True)

    epoch_csv = log_path / "epoch_metrics.csv"
    step_csv = log_path / "step_metrics.csv"
    saved: List[Path] = []

    if epoch_csv.exists():
        ep = _read_csv(epoch_csv)
        epochs = ep.get("epoch", [])

        # 1. Training vs validation loss
        fig, ax = plt.subplots(figsize=(7, 4.5))
        tx, ty = _filter_xy(epochs, ep.get("train_loss", []))
        if tx:
            ax.plot(tx, ty, marker="o", label="Train Loss")
        vx, vy = _filter_xy(epochs, ep.get("val_loss", []))
        if vx:
            ax.plot(vx, vy, marker="s", label="Validation Loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("Training vs Validation Loss")
        ax.grid(True, alpha=0.3)
        if tx or vx:
            ax.legend()
        loss_file = out_path / "loss.png"
        fig.tight_layout()
        fig.savefig(loss_file, dpi=150)
        plt.close(fig)
        saved.append(loss_file)

        # 2. Validation accuracy (exact-match and token-level)
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ex, ey = _filter_xy(epochs, ep.get("exact_match_acc", []))
        tokx, toky = _filter_xy(epochs, ep.get("token_acc", []))
        if ex:
            ax.plot(ex, ey, marker="o", label="Exact-Match Accuracy")
        if tokx:
            ax.plot(tokx, toky, marker="s", label="Token-Level Accuracy")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy")
        ax.set_ylim(-0.05, 1.05)
        ax.set_title("Validation Accuracy")
        ax.grid(True, alpha=0.3)
        if ex or tokx:
            ax.legend()
        else:
            ax.text(
                0.5,
                0.5,
                "No validation data available",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
        acc_file = out_path / "accuracy.png"
        fig.tight_layout()
        fig.savefig(acc_file, dpi=150)
        plt.close(fig)
        saved.append(acc_file)

    if step_csv.exists():
        st = _read_csv(step_csv)
        steps = st.get("step", [])

        # 3. Learning-rate schedule
        fig, ax = plt.subplots(figsize=(7, 4.5))
        lx, ly = _filter_xy(steps, st.get("lr", []))
        if lx:
            ax.plot(lx, ly, label="Learning Rate")
        ax.set_xlabel("Step")
        ax.set_ylabel("Learning Rate")
        ax.set_title("Learning-Rate Schedule")
        ax.grid(True, alpha=0.3)
        if lx:
            ax.legend()
        lr_file = out_path / "lr_schedule.png"
        fig.tight_layout()
        fig.savefig(lr_file, dpi=150)
        plt.close(fig)
        saved.append(lr_file)

        # 4. Gradient norm
        fig, ax = plt.subplots(figsize=(7, 4.5))
        gx, gy = _filter_xy(steps, st.get("grad_norm", []))
        if gx:
            ax.plot(gx, gy, alpha=0.7, linewidth=0.8, label="Grad Norm (pre-clip)")
        ax.set_xlabel("Step")
        ax.set_ylabel("L2 Norm")
        ax.set_title("Gradient Norm")
        ax.grid(True, alpha=0.3)
        if gx:
            ax.legend()
        grad_file = out_path / "grad_norm.png"
        fig.tight_layout()
        fig.savefig(grad_file, dpi=150)
        plt.close(fig)
        saved.append(grad_file)

    return saved
