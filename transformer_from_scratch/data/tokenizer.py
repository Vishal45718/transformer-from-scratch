"""Simple Unicode-aware tokenizer and JSON-serializable vocabulary."""
from collections import Counter
import json
from pathlib import Path
import re
from typing import Dict, Iterable, List, Optional, Sequence, Union


PAD_TOKEN = "<pad>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"

SPECIAL_TOKENS: List[str] = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN]
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def tokenize(text: str) -> List[str]:
    """Lowercase and split text into word and punctuation tokens."""
    return _TOKEN_RE.findall(text.lower().strip())


class Vocabulary:
    """Bidirectional token <-> ID mapping with PAD, BOS, EOS, and UNK tokens."""

    def __init__(self, tokens: Optional[Sequence[str]] = None) -> None:
        self.itos: List[str] = []
        self.stoi: Dict[str, int] = {}
        for tok in SPECIAL_TOKENS:
            self._add(tok)
        if tokens is not None:
            for tok in tokens:
                self._add(tok)

    def _add(self, token: str) -> int:
        if token not in self.stoi:
            self.stoi[token] = len(self.itos)
            self.itos.append(token)
        return self.stoi[token]

    @property
    def pad_id(self) -> int:
        return self.stoi[PAD_TOKEN]

    @property
    def bos_id(self) -> int:
        return self.stoi[BOS_TOKEN]

    @property
    def eos_id(self) -> int:
        return self.stoi[EOS_TOKEN]

    @property
    def unk_id(self) -> int:
        return self.stoi[UNK_TOKEN]

    def __len__(self) -> int:
        return len(self.itos)

    def token_to_id(self, token: str) -> int:
        """Convert a token string to its integer ID, falling back to UNK."""
        return self.stoi.get(token, self.unk_id)

    def id_to_token(self, idx: int) -> str:
        """Convert an integer ID to its token string, falling back to UNK."""
        if 0 <= idx < len(self.itos):
            return self.itos[idx]
        return UNK_TOKEN

    @classmethod
    def build(
        cls,
        token_lists: Iterable[Sequence[str]],
        min_freq: int = 1,
        max_size: Optional[int] = None,
    ) -> "Vocabulary":
        """Build a vocabulary from tokenized sentences."""
        counter: Counter[str] = Counter()
        for toks in token_lists:
            counter.update(toks)

        vocab = cls()
        # Sort by frequency descending, then alphabetically for determinism.
        candidates = sorted(
            ((tok, freq) for tok, freq in counter.items() if freq >= min_freq and tok not in vocab.stoi),
            key=lambda kv: (-kv[1], kv[0]),
        )
        if max_size is not None:
            budget = max(0, max_size - len(SPECIAL_TOKENS))
            candidates = candidates[:budget]
        for tok, _ in candidates:
            vocab._add(tok)
        return vocab

    def encode(
        self,
        tokens: Sequence[str],
        add_bos: bool = False,
        add_eos: bool = False,
        max_len: Optional[int] = None,
    ) -> List[int]:
        """Convert tokens to IDs with optional BOS/EOS and length truncation."""
        ids = [self.token_to_id(t) for t in tokens]
        if max_len is not None:
            reserve = int(add_bos) + int(add_eos)
            keep = max(0, max_len - reserve)
            ids = ids[:keep]
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids: Sequence[int], skip_special: bool = True) -> List[str]:
        """Convert IDs back to tokens, optionally skipping special tokens."""
        special = set(SPECIAL_TOKENS)
        out: List[str] = []
        for idx in ids:
            tok = self.id_to_token(int(idx))
            if skip_special and tok in special:
                continue
            out.append(tok)
        return out

    def save(self, path: Union[str, Path]) -> None:
        """Save vocabulary to a UTF-8 JSON file."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            json.dump({"itos": self.itos}, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "Vocabulary":
        """Load vocabulary from a UTF-8 JSON file."""
        with Path(path).open("r", encoding="utf-8") as f:
            data = json.load(f)
        itos = data["itos"]
        vocab = cls()
        vocab.itos = list(itos)
        vocab.stoi = {tok: idx for idx, tok in enumerate(vocab.itos)}
        return vocab
