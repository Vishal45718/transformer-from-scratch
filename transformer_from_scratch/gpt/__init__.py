"""Decoder-only GPT-style Transformer package (educational implementation)."""
from gpt.config import GPTConfig
from gpt.data import SMALL_TEXT_CORPUS, CharTokenizer, TextDataset, shift_inputs_targets
from gpt.model import (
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
    "CausalSelfAttention",
    "FeedForward",
    "DecoderBlock",
    "GPTLanguageModel",
]
