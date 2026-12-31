"""English-to-French parallel translation dataset and dynamic batch collation.

Recommended public dataset:
    Tatoeba English-French sentence pairs packaged by ManyThings.org:
    https://www.manythings.org/anki/fra-eng.zip
    License: CC BY 2.0 FR (Tatoeba Project; attribution required).
"""
from pathlib import Path
import random
from typing import List, Optional, Sequence, Tuple, Union

import torch
from torch.utils.data import Dataset

from .tokenizer import PAD_ID, Vocabulary, tokenize


Pair = Tuple[str, str]


def load_tsv_pairs(
    path: Union[str, Path],
    max_pairs: Optional[int] = None,
) -> List[Pair]:
    """Load English-French pairs from a tab-separated file (``en\\tfr[\\tattr]``)."""
    pairs: List[Pair] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            en, fr = parts[0].strip(), parts[1].strip()
            if en and fr:
                pairs.append((en, fr))
                if max_pairs is not None and len(pairs) >= max_pairs:
                    break
    return pairs


def split_translation_pairs(
    pairs: Sequence[Pair],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List[Pair], List[Pair], List[Pair]]:
    """Deterministically split parallel pairs into (train, val, test)."""
    if not (0.0 < train_ratio < 1.0) or not (0.0 <= val_ratio < 1.0):
        raise ValueError("Invalid split ratios")
    if train_ratio + val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio must be < 1.0")

    shuffled = list(pairs)
    random.Random(seed).shuffle(shuffled)
    n = len(shuffled)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    return shuffled[:n_train], shuffled[n_train : n_train + n_val], shuffled[n_train + n_val :]


class TranslationDataset(Dataset):
    """Parallel translation dataset returning (src_ids, tgt_in_ids, tgt_out_ids).

    - ``src_ids``: tokenized source + EOS (truncated to ``max_len``).
    - ``tgt_in_ids``: BOS + tokenized target (truncated to ``max_len``).
    - ``tgt_out_ids``: tokenized target + EOS (aligned with ``tgt_in_ids``).
    """

    def __init__(
        self,
        pairs: Sequence[Pair],
        src_vocab: Vocabulary,
        tgt_vocab: Vocabulary,
        max_len: int = 64,
    ) -> None:
        if max_len < 2:
            raise ValueError(f"max_len must be >= 2 to hold BOS/EOS, got {max_len}")
        self.pairs = list(pairs)
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[List[int], List[int], List[int]]:
        src_text, tgt_text = self.pairs[idx]
        src_ids = self.src_vocab.encode(tokenize(src_text), add_eos=True, max_len=self.max_len)

        # Truncate target body once so tgt_in and tgt_out stay strictly aligned.
        tgt_body = [self.tgt_vocab.token_to_id(t) for t in tokenize(tgt_text)]
        tgt_body = tgt_body[: self.max_len - 1]
        tgt_in_ids = [self.tgt_vocab.bos_id] + tgt_body
        tgt_out_ids = tgt_body + [self.tgt_vocab.eos_id]
        return src_ids, tgt_in_ids, tgt_out_ids


def translation_collate(
    batch: Sequence[Tuple[Sequence[int], Sequence[int], Sequence[int]]],
    pad_id: int = PAD_ID,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dynamically pad a batch of (src, tgt_in, tgt_out) sequences to batch max lengths."""
    src_max = max(len(item[0]) for item in batch)
    tgt_max = max(len(item[1]) for item in batch)

    src = torch.full((len(batch), src_max), pad_id, dtype=torch.long)
    tgt_in = torch.full((len(batch), tgt_max), pad_id, dtype=torch.long)
    tgt_out = torch.full((len(batch), tgt_max), pad_id, dtype=torch.long)

    for i, (s, ti, to) in enumerate(batch):
        src[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        tgt_in[i, : len(ti)] = torch.tensor(ti, dtype=torch.long)
        tgt_out[i, : len(to)] = torch.tensor(to, dtype=torch.long)

    return src, tgt_in, tgt_out
