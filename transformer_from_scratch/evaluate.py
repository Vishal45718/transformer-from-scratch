"""Standalone evaluation script for the Transformer copy task."""
import torch

from config import TransformerConfig
from data import make_splits
from inference import exact_accuracy, show_samples
from model import Transformer


def main() -> None:
    cfg = TransformerConfig()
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
    )
    acc = exact_accuracy(model, test_seqs, cfg=cfg)
    print(f"Exact-match accuracy on {len(test_seqs)} unseen sequences: {acc:.1%}")
    show_samples(model, test_seqs[:3])


if __name__ == "__main__":
    main()
