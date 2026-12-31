"""Full Encoder-Decoder Transformer model."""
from typing import Optional

import torch
import torch.nn as nn

from transformer.config import TransformerConfig
from .decoder import DecoderBlock
from .embeddings import InputLayer
from .encoder import EncoderBlock


class Transformer(nn.Module):
    """Encoder-Decoder Transformer ("Attention Is All You Need", 2017)."""

    def __init__(
        self,
        vocab: int = TransformerConfig.vocab_size,
        d_model: int = TransformerConfig.d_model,
        n_heads: int = TransformerConfig.n_heads,
        d_ff: int = TransformerConfig.d_ff,
        n_layers: int = TransformerConfig.n_layers,
        dropout: float = TransformerConfig.dropout,
        pad_id: int = TransformerConfig.pad_id,
        max_pe_len: int = TransformerConfig.max_pe_len,
        src_vocab: Optional[int] = None,
        tgt_vocab: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.pad_id = pad_id
        src_v = vocab if src_vocab is None else src_vocab
        tgt_v = vocab if tgt_vocab is None else tgt_vocab
        self.src_in = InputLayer(src_v, d_model, dropout, max_len=max_pe_len)
        self.tgt_in = InputLayer(tgt_v, d_model, dropout, max_len=max_pe_len)
        self.encoder = nn.ModuleList(
            EncoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)
        )
        self.decoder = nn.ModuleList(
            DecoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)
        )
        self.out = nn.Linear(d_model, tgt_v)

    def make_src_mask(self, src: torch.Tensor) -> torch.Tensor:
        """Return boolean mask of shape (B, 1, 1, S) where True means non-PAD."""
        return (src != self.pad_id)[:, None, None, :]

    def make_tgt_mask(self, tgt: torch.Tensor) -> torch.Tensor:
        """Return causal + non-PAD boolean mask of shape (B, 1, T, T)."""
        T = tgt.size(1)
        causal = torch.ones(T, T, dtype=torch.bool, device=tgt.device).tril()
        not_pad = (tgt != self.pad_id)[:, None, None, :]
        return not_pad & causal

    def encode(self, src: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        x = self.src_in(src)
        for block in self.encoder:
            x = block(x, src_mask)
        return x  # (B, S, D)

    def decode(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        src_mask: torch.Tensor,
    ) -> torch.Tensor:
        y = self.tgt_in(tgt)
        tgt_mask = self.make_tgt_mask(tgt)
        for block in self.decoder:
            y = block(y, memory, tgt_mask, src_mask)
        return self.out(y)  # (B, T, V) logits

    def forward(self, src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        src_mask = self.make_src_mask(src)
        return self.decode(tgt, self.encode(src, src_mask), src_mask)
