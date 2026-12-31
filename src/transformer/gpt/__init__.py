"""Decoder-only GPT-style Transformer package (educational implementation)."""
from transformer.gpt.config import GPTConfig
from transformer.gpt.data import SMALL_TEXT_CORPUS, CharTokenizer, TextDataset, shift_inputs_targets
from transformer.gpt.decoding import logits_to_probs, sample_next_token
from transformer.gpt.model import (
    CausalSelfAttention,
    DecoderBlock,
    FeedForward,
    GPTLanguageModel,
)

__all__ = [
    "GPTConfig",
    "CharTokenizer",
    "TextDataset",
    "SMALL_TEXT_CORPUS",
    "shift_inputs_targets",
    "logits_to_probs",
    "sample_next_token",
    "CausalSelfAttention",
    "FeedForward",
    "DecoderBlock",
    "GPTLanguageModel",
]
