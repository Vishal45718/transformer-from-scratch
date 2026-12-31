"""Synthetic sequence-copying dataset and batch collation."""
import random
from typing import List, Sequence, Tuple

import torch
from torch.utils.data import Dataset

from transformer.config import TransformerConfig


def random_sequence(
    rng: random.Random,
    min_len: int = TransformerConfig.min_len,
    max_len: int = TransformerConfig.max_len,
) -> Tuple[int, ...]:
    """Generate a random tuple of digit tokens in [0, 9]."""
    return tuple(rng.randrange(10) for _ in range(rng.randint(min_len, max_len)))


def make_splits(
    n_train: int,
    n_test: int,
    seed: int = TransformerConfig.data_seed,
) -> Tuple[List[Tuple[int, ...]], List[Tuple[int, ...]]]:
    """Create train and test splits where test sequences never appear in train."""
    rng = random.Random(seed)
    test = set()
    while len(test) < n_test:
        test.add(random_sequence(rng))
    train: List[Tuple[int, ...]] = []
    while len(train) < n_train:
        s = random_sequence(rng)
        if s not in test:
            train.append(s)
    return train, sorted(test, key=lambda s: rng.random())


class CopyDataset(Dataset):
    """Dataset wrapping a list of integer token sequences."""

    def __init__(self, seqs: Sequence[Tuple[int, ...]]) -> None:
        self.seqs = seqs

    def __len__(self) -> int:
        return len(self.seqs)

    def __getitem__(self, idx: int) -> Tuple[int, ...]:
        return self.seqs[idx]


def collate(
    seqs: Sequence[Tuple[int, ...]],
    pad_id: int = TransformerConfig.pad_id,
    bos_id: int = TransformerConfig.bos_id,
    eos_id: int = TransformerConfig.eos_id,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collate sequences into (src, tgt_in, tgt_out) padded tensors.

    src = x + PAD;  tgt_in = BOS + x;  tgt_out = x + EOS.
    """
    L = max(len(s) for s in seqs)
    src = torch.tensor([list(s) + [pad_id] * (L - len(s)) for s in seqs])
    tgt_in = torch.tensor([[bos_id] + list(s) + [pad_id] * (L - len(s)) for s in seqs])
    tgt_out = torch.tensor([list(s) + [eos_id] + [pad_id] * (L - len(s)) for s in seqs])
    return src, tgt_in, tgt_out
