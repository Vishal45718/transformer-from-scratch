"""Tests for the decoder-only GPT-style Transformer."""
import pytest
import torch

from gpt.config import GPTConfig
from gpt.data import SMALL_TEXT_CORPUS, CharTokenizer, TextDataset, shift_inputs_targets
from gpt.model import (
    CausalSelfAttention,
    DecoderBlock,
    FeedForward,
    GPTLanguageModel,
    causal_self_attention,
)
from train_gpt import compute_lm_loss


def _small_config(**overrides) -> GPTConfig:
    defaults = dict(
        vocab_size=32,
        block_size=16,
        d_model=24,
        n_heads=4,
        n_layers=2,
        d_ff=96,
        dropout=0.0,
    )
    defaults.update(overrides)
    return GPTConfig(**defaults)


def test_tensor_dimensions():
    """Verify shapes of embeddings, attention, FFN, decoder block, and LM head."""
    cfg = _small_config()
    model = GPTLanguageModel(cfg).eval()
    B, T = 3, 10
    idx = torch.randint(0, cfg.vocab_size, (B, T))

    # Token & positional embeddings
    tok_emb = model.token_embedding(idx)
    pos_emb = model.position_embedding(torch.arange(T))
    assert tok_emb.shape == (B, T, cfg.d_model)
    assert pos_emb.shape == (T, cfg.d_model)

    # Multi-head causal self-attention
    attn = CausalSelfAttention(cfg).eval()
    x = tok_emb + pos_emb
    attn_out = attn(x)
    assert attn_out.shape == (B, T, cfg.d_model)
    assert attn.last_weights is not None
    assert attn.last_weights.shape == (B, cfg.n_heads, T, T)

    # Feed-forward network with GELU
    ffn = FeedForward(cfg).eval()
    assert isinstance(ffn.act, torch.nn.GELU)
    assert ffn(x).shape == (B, T, cfg.d_model)

    # Decoder block
    block = DecoderBlock(cfg).eval()
    assert block(x).shape == (B, T, cfg.d_model)

    # Full forward pass (includes final LayerNorm + LM projection)
    logits = model(idx)
    assert logits.shape == (B, T, cfg.vocab_size)


def test_causal_masking_weights_and_invariance():
    """Future tokens must have zero attention weight and zero effect on earlier logits."""
    torch.manual_seed(0)
    cfg = _small_config(dropout=0.0)
    model = GPTLanguageModel(cfg).eval()

    # 1. Verify raw causal_self_attention helper zeroes upper triangle
    B, H, T, D_h = 2, cfg.n_heads, 6, cfg.d_model // cfg.n_heads
    q = torch.randn(B, H, T, D_h)
    k = torch.randn(B, H, T, D_h)
    v = torch.randn(B, H, T, D_h)
    mask = torch.tril(torch.ones(T, T)).view(1, 1, T, T)
    _, weights = causal_self_attention(q, k, v, mask)
    upper = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    assert torch.all(weights[:, :, upper] == 0.0)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(B, H, T))

    # 2. Verify changing future tokens does not alter earlier predictions
    seq1 = torch.tensor([[1, 4, 7, 2, 9, 11]])
    seq2 = torch.tensor([[1, 4, 7, 15, 20, 3]])  # identical prefix [:3], different future [3:]
    with torch.no_grad():
        logits1 = model(seq1)
        logits2 = model(seq2)
    assert torch.allclose(logits1[:, :3, :], logits2[:, :3, :], atol=1e-6)
    assert not torch.allclose(logits1[:, 3:, :], logits2[:, 3:, :])


def test_forward_pass_and_sequence_limit():
    """Forward pass produces finite logits and rejects sequences longer than block_size."""
    cfg = _small_config(block_size=8)
    model = GPTLanguageModel(cfg).eval()

    idx_ok = torch.randint(0, cfg.vocab_size, (2, 8))
    logits = model(idx_ok)
    assert logits.shape == (2, 8, cfg.vocab_size)
    assert torch.isfinite(logits).all()

    idx_too_long = torch.randint(0, cfg.vocab_size, (2, 9))
    with pytest.raises(AssertionError):
        model(idx_too_long)


def test_input_target_shifting_and_backpropagation():
    """Verify shifted next-token loss, gradient flow to all modules, and loss decrease."""
    torch.manual_seed(42)
    tokens = torch.tensor([[10, 11, 12, 13, 14]])
    x, y = shift_inputs_targets(tokens)
    assert torch.equal(x, torch.tensor([[10, 11, 12, 13]]))
    assert torch.equal(y, torch.tensor([[11, 12, 13, 14]]))

    tokenizer = CharTokenizer(SMALL_TEXT_CORPUS)
    ds = TextDataset(tokenizer.encode(SMALL_TEXT_CORPUS), block_size=16)
    sample_x, sample_y = ds[0]
    assert sample_x.shape == (16,) and sample_y.shape == (16,)
    assert torch.equal(sample_x[1:], sample_y[:-1])

    cfg = _small_config(vocab_size=tokenizer.vocab_size, block_size=16)
    model = GPTLanguageModel(cfg).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

    batch_x = sample_x.unsqueeze(0).repeat(4, 1)
    batch_y = sample_y.unsqueeze(0).repeat(4, 1)

    initial_loss = compute_lm_loss(model(batch_x), batch_y)
    optimizer.zero_grad()
    initial_loss.backward()

    # Check gradients exist and are finite across all major components
    named_checks = [
        ("token_embedding", model.token_embedding.weight),
        ("position_embedding", model.position_embedding.weight),
        ("block0_ln1", model.blocks[0].ln_1.weight),
        ("block0_attn", model.blocks[0].attn.c_attn.weight),
        ("block0_ffn", model.blocks[0].ffn.fc_in.weight),
        ("ln_f", model.ln_f.weight),
        ("lm_head", model.lm_head.weight),
    ]
    for name, param in named_checks:
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"
        assert param.grad.abs().sum() > 0, f"Zero gradient for {name}"

    optimizer.step()
    for _ in range(15):
        optimizer.zero_grad()
        loss = compute_lm_loss(model(batch_x), batch_y)
        loss.backward()
        optimizer.step()

    assert loss.item() < initial_loss.item()


def test_autoregressive_generation():
    """Verify autoregressive generation extends prompts, crops context, and preserves prefix."""
    torch.manual_seed(7)
    cfg = _small_config(block_size=8, vocab_size=20)
    model = GPTLanguageModel(cfg).eval()

    prompt = torch.tensor([[1, 2, 3, 4]])
    # Generate past block_size (4 + 10 = 14 > 8) to exercise context cropping
    out_greedy_1 = model.generate(prompt, max_new_tokens=10, temperature=0.0)
    out_greedy_2 = model.generate(prompt, max_new_tokens=10, temperature=0.0)

    assert out_greedy_1.shape == (1, 14)
    assert torch.equal(out_greedy_1[:, :4], prompt)
    assert torch.equal(out_greedy_1, out_greedy_2)
    assert ((out_greedy_1 >= 0) & (out_greedy_1 < cfg.vocab_size)).all()

    # Sampling with top_k should also produce valid token IDs of the expected length
    out_sampled = model.generate(prompt, max_new_tokens=6, temperature=1.0, top_k=5)
    assert out_sampled.shape == (1, 10)
    assert torch.equal(out_sampled[:, :4], prompt)
