"""Entry point for running sanity checks and training the Transformer copy task."""
import argparse
import sys
from dataclasses import replace
from pathlib import Path

import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from transformer.config import TransformerConfig
from transformer.data import CopyDataset, collate, make_splits
from transformer.inference import show_heatmap, show_samples
from transformer.model import Transformer
from tests.test_transformer import run_checks
from transformer.training import train_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Transformer on the copy task.")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume.")
    parser.add_argument("--checkpoint-dir", type=str, default="experiments/copy_task/checkpoints", help="Checkpoint dir.")
    parser.add_argument("--log-dir", type=str, default="experiments/copy_task/logs", help="Directory for CSV logs and plots.")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of training epochs.")
    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=None,
        help="Override label smoothing factor in [0.0, 1.0).",
    )
    parser.add_argument("--no-val", action="store_true", help="Run without validation data.")
    args = parser.parse_args()

    cfg = TransformerConfig()
    if args.epochs is not None:
        cfg = replace(cfg, epochs=args.epochs)
    if args.label_smoothing is not None:
        cfg = replace(cfg, label_smoothing=args.label_smoothing)
    run_checks()
    torch.manual_seed(cfg.train_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_seqs, test_seqs = make_splits(
        n_train=cfg.n_train,
        n_test=cfg.n_test,
        seed=cfg.data_seed,
    )
    loader = DataLoader(
        CopyDataset(train_seqs),
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=collate,
    )

    model = Transformer(
        vocab=cfg.vocab_size,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        d_ff=cfg.d_ff,
        n_layers=cfg.n_layers,
        dropout=cfg.dropout,
        pad_id=cfg.pad_id,
        max_pe_len=cfg.max_pe_len,
    ).to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    samples = test_seqs[:3]
    print("\nBEFORE training:")
    show_samples(model, samples)

    val_seqs = None if args.no_val else test_seqs
    train_model(
        model,
        loader,
        val_seqs,
        cfg=cfg,
        checkpoint_dir=args.checkpoint_dir,
        log_dir=args.log_dir,
        resume_path=args.resume,
        device=device,
    )

    print("\nAFTER training:")
    show_samples(model, samples)
    print("  The example from the brief:")
    show_samples(model, [(3, 7, 2, 9, 4)])

    # Attention maps for one example, using teacher forcing on the true target.
    src, tgt_in, _ = collate([(3, 7, 2, 9, 4)])
    src, tgt_in = src.to(device), tgt_in.to(device)
    model.eval()
    with torch.no_grad():
        model(src, tgt_in)
    for n, block in enumerate(model.decoder, 1):
        print(
            f"\nDecoder layer {n} cross-attention, mean of heads "
            "(rows: decoder input, columns: source):"
        )
        show_heatmap(block.cross_attn.last_weights[0].mean(0), tgt_in[0].tolist(), src[0].tolist())
    print("\nDecoder layer 1 masked self-attention, head 0 (upper triangle is zero):")
    show_heatmap(
        model.decoder[0].self_attn.last_weights[0, 0],
        tgt_in[0].tolist(),
        tgt_in[0].tolist(),
    )


if __name__ == "__main__":
    main()
