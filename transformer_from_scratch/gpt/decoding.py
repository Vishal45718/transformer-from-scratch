"""Decoding strategies and probability normalization for GPT generation."""
from typing import Optional

import torch
import torch.nn.functional as F


def logits_to_probs(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
) -> torch.Tensor:
    """Convert raw logits into a normalized probability distribution.

    Applies temperature scaling, optional top-k filtering, and optional top-p
    (nucleus) filtering while guaranteeing a valid, normalized distribution.

    Args:
        logits: Unnormalized scores of shape (..., vocab_size).
        temperature: Positive temperature (> 0). Lower values sharpen the
            distribution; higher values flatten it.
        top_k: If set, keep only the top_k highest-logit tokens.
        top_p: If set in (0.0, 1.0], keep the smallest set of top tokens whose
            cumulative probability is >= top_p (always keeping at least 1 token).

    Returns:
        Normalized probabilities of shape (..., vocab_size) summing to 1.0.
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0 for sampling, got {temperature}")
    if top_k is not None and top_k <= 0:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    if top_p is not None and not (0.0 < top_p <= 1.0):
        raise ValueError(f"top_p must be in (0.0, 1.0], got {top_p}")

    scaled = logits / temperature

    if top_k is not None and top_k < scaled.size(-1):
        top_vals, _ = torch.topk(scaled, top_k, dim=-1)
        cutoff = top_vals[..., -1, None]
        scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))

    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True, dim=-1)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        # Shift right by 1 so the token that crosses top_p is kept, and
        # the highest-probability token is never masked out.
        sorted_remove = cumulative_probs > top_p
        sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()
        sorted_remove[..., 0] = False

        remove_mask = torch.zeros_like(scaled, dtype=torch.bool).scatter_(
            -1, sorted_indices, sorted_remove
        )
        scaled = scaled.masked_fill(remove_mask, float("-inf"))

    probs = F.softmax(scaled, dim=-1)
    if not torch.isfinite(probs).all():
        raise ValueError("Logits produced non-finite probabilities (e.g. all -inf or NaN).")

    probs = probs.clamp(min=0.0)
    prob_sum = probs.sum(dim=-1, keepdim=True)
    if (prob_sum <= 0).any():
        raise ValueError("Probability distribution sums to zero.")
    return probs / prob_sum


def sample_next_token(
    logits: torch.Tensor,
    do_sample: bool = True,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Select the next token ID from logits using greedy or sampling decoding.

    Args:
        logits: Next-token logits of shape (B, vocab_size).
        do_sample: If False (or temperature == 0.0), use deterministic greedy argmax.
        temperature: Sampling temperature (> 0 when sampling; 0.0 triggers greedy).
        top_k: Optional top-k cutoff.
        top_p: Optional nucleus probability threshold in (0.0, 1.0].
        generator: Optional torch.Generator for reproducible sampling.

    Returns:
        Selected token IDs of shape (B, 1).
    """
    if not do_sample or temperature == 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    probs = logits_to_probs(logits, temperature=temperature, top_k=top_k, top_p=top_p)
    return torch.multinomial(probs, num_samples=1, generator=generator)
