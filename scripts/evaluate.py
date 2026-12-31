"""Standalone evaluation script for the Transformer copy task."""
import argparse

import torch

from transformer.config import TransformerConfig
from transformer.data import make_splits
from transformer.inference import show_samples
from transformer.model import Transformer
from transformer.training.checkpoint import load_checkpoint
from transformer.training.evaluator import evaluate_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Transformer on the copy task.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional checkpoint path.")
    args = parser.parse_args()

    cfg = TransformerConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, test_seqs = make_splits(n_train=cfg.n_train, n_test=cfg.n_test, seed=cfg.data_seed)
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

    if args.checkpoint is not None:
        load_checkpoint(args.checkpoint, model=model, device=device)
        print(f"Loaded checkpoint: {args.checkpoint}")

    metrics = evaluate_model(model, test_seqs, cfg=cfg, device=device)
    print(f"Validation loss:      {metrics['val_loss']:.4f}")
    print(f"Token-level accuracy: {metrics['token_acc']:.1%}")
    print(f"Exact-match accuracy: {metrics['exact_match_acc']:.1%} ({len(test_seqs)} seqs)")
    show_samples(model, test_seqs[:3])


if __name__ == "__main__":
    main()
