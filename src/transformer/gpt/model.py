"""Decoder-only GPT-style Transformer implemented from scratch in PyTorch.

Architecture overview (Pre-LN GPT):
1. Token embeddings + learned positional embeddings
2. Stack of N DecoderBlocks, each with:
   - Pre-LayerNorm -> Multi-Head Causal Self-Attention -> Residual connection
   - Pre-LayerNorm -> Feed-Forward Network (GELU)     -> Residual connection
3. Final LayerNorm
4. Language-model output projection (logits over vocabulary)
"""
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformer.gpt.config import GPTConfig
from transformer.gpt.decoding import sample_next_token


def causal_self_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal_mask: torch.Tensor,
    dropout: Optional[nn.Dropout] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute scaled dot-product causal self-attention.

    Args:
        q: Query tensor of shape (B, H, T, D_head).
        k: Key tensor of shape (B, H, T, D_head).
        v: Value tensor of shape (B, H, T, D_head).
        causal_mask: Lower-triangular boolean or 0/1 mask broadcastable to (1, 1, T, T).
            Positions with 0 / False are masked out with -inf so tokens cannot
            attend to future positions.
        dropout: Optional dropout layer applied to attention weights.

    Returns:
        out: Attended values of shape (B, H, T, D_head).
        weights: Attention probabilities of shape (B, H, T, T).
    """
    head_dim = q.size(-1)
    # (B, H, T, D_head) @ (B, H, D_head, T) -> (B, H, T, T)
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(head_dim)

    # Mask out future positions (upper triangle) before softmax
    scores = scores.masked_fill(causal_mask == 0, float("-inf"))
    weights = F.softmax(scores, dim=-1)
    if dropout is not None:
        weights = dropout(weights)

    out = weights @ v  # (B, H, T, D_head)
    return out, weights


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with a registered lower-triangular mask."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        assert config.d_model % config.n_heads == 0, (
            f"d_model ({config.d_model}) must be divisible by n_heads ({config.n_heads})"
        )
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.d_model = config.d_model

        # Combined Q, K, V linear projection for efficiency and clarity
        self.c_attn = nn.Linear(config.d_model, 3 * config.d_model, bias=config.bias)
        self.c_proj = nn.Linear(config.d_model, config.d_model, bias=config.bias)

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # Lower-triangular causal mask: 1 = allowed, 0 = masked (future token)
        mask = torch.tril(torch.ones(config.block_size, config.block_size))
        self.register_buffer("causal_mask", mask.view(1, 1, config.block_size, config.block_size))

        self.last_weights: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply multi-head causal self-attention to input x of shape (B, T, d_model)."""
        B, T, C = x.shape
        assert T <= self.causal_mask.size(-1), (
            f"Sequence length {T} exceeds block_size {self.causal_mask.size(-1)}"
        )

        # Project to Q, K, V and split across heads: (B, T, 3 * C) -> 3 x (B, H, T, head_dim)
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.d_model, dim=2)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        mask = self.causal_mask[:, :, :T, :T]
        out, weights = causal_self_attention(q, k, v, mask, dropout=self.attn_dropout)
        self.last_weights = weights.detach()

        # Reassemble heads: (B, H, T, head_dim) -> (B, T, d_model)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(out))


class FeedForward(nn.Module):
    """Position-wise feed-forward network with GELU activation."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.fc_in = nn.Linear(config.d_model, config.d_ff, bias=config.bias)
        self.act = nn.GELU()
        self.fc_out = nn.Linear(config.d_ff, config.d_model, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply Linear -> GELU -> Linear -> Dropout to (B, T, d_model)."""
        x = self.fc_in(x)
        x = self.act(x)
        x = self.fc_out(x)
        return self.dropout(x)


class DecoderBlock(nn.Module):
    """Single GPT decoder block using Pre-LayerNorm and residual connections."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.d_model)
        self.ffn = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with Pre-LayerNorm and residual connections."""
        x = x + self.attn(self.ln_1(x))
        x = x + self.ffn(self.ln_2(x))
        return x


class GPTLanguageModel(nn.Module):
    """Decoder-only GPT-style Transformer for autoregressive language modeling."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config

        # 1. Token embeddings & 2. Learned positional embeddings
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(config.block_size, config.d_model)
        self.drop = nn.Dropout(config.dropout)

        # 8. Stack of decoder blocks
        self.blocks = nn.ModuleList([DecoderBlock(config) for _ in range(config.n_layers)])

        # 9. Final LayerNorm
        self.ln_f = nn.LayerNorm(config.d_model)

        # 10. Language-model output projection
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        """Initialize weights following GPT-style normal initialization."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """Compute next-token logits for token index tensor idx of shape (B, T).

        Args:
            idx: Integer token IDs of shape (B, T), where T <= block_size.

        Returns:
            logits: Unnormalized vocabulary scores of shape (B, T, vocab_size).
        """
        B, T = idx.shape
        assert T <= self.config.block_size, (
            f"Input sequence length {T} exceeds block_size {self.config.block_size}"
        )

        positions = torch.arange(0, T, dtype=torch.long, device=idx.device)  # (T,)
        tok_emb = self.token_embedding(idx)  # (B, T, d_model)
        pos_emb = self.position_embedding(positions)  # (T, d_model)

        x = self.drop(tok_emb + pos_emb)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)  # (B, T, vocab_size)
        return logits

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        do_sample: bool = True,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        eos_token_id: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> torch.Tensor:
        """Autoregressively generate up to max_new_tokens tokens conditioned on idx.

        Args:
            idx: Conditioning prompt token IDs of shape (B, T).
            max_new_tokens: Maximum number of new tokens to append (>= 0).
            do_sample: If False (or temperature == 0.0), use greedy argmax decoding.
            temperature: Softmax temperature (> 0 for sampling; 0.0 triggers greedy).
            top_k: If set, restrict sampling to the top_k highest-probability tokens.
            top_p: If set in (0.0, 1.0], restrict sampling to the smallest nucleus
                of tokens with cumulative probability >= top_p.
            eos_token_id: Optional end-of-sequence token ID. Generation stops early
                once every sequence in the batch has emitted eos_token_id.
            seed: Optional random seed for reproducible sampling via a local Generator.

        Returns:
            Extended token sequence of shape (B, T + generated_len).
        """
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")
        if max_new_tokens == 0:
            return idx.clone()

        generator = None
        if seed is not None:
            generator = torch.Generator(device=idx.device)
            generator.manual_seed(seed)

        was_training = self.training
        self.eval()

        finished = (
            torch.zeros(idx.size(0), dtype=torch.bool, device=idx.device)
            if eos_token_id is not None
            else None
        )

        for _ in range(max_new_tokens):
            # Crop context to the last block_size tokens if sequence grows longer
            idx_cond = idx[:, -self.config.block_size :]
            next_logits = self(idx_cond)[:, -1, :]  # (B, vocab_size)

            next_token = sample_next_token(
                next_logits,
                do_sample=do_sample,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                generator=generator,
            )

            if finished is not None and eos_token_id is not None:
                # Keep already-finished batch items at eos_token_id
                next_token = torch.where(
                    finished.unsqueeze(-1),
                    torch.full_like(next_token, eos_token_id),
                    next_token,
                )
                finished = finished | (next_token.squeeze(-1) == eos_token_id)
                idx = torch.cat((idx, next_token), dim=1)
                if finished.all():
                    break
            else:
                idx = torch.cat((idx, next_token), dim=1)

        if was_training:
            self.train()
        return idx
