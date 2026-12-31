"""Tests for the decoder-only GPT-style Transformer."""
import pytest
import torch

from transformer.gpt.config import GPTConfig
from transformer.gpt.data import SMALL_TEXT_CORPUS, CharTokenizer, TextDataset, shift_inputs_targets
from transformer.gpt.decoding import logits_to_probs, sample_next_token
from transformer.gpt.model import (
    CausalSelfAttention,
    DecoderBlock,
    FeedForward,
    GPTLanguageModel,
    causal_self_attention,
)
from scripts.train_gpt import compute_lm_loss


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


def test_probability_distribution_normalization_and_filtering():
    """Verify temperature, top-k, top-p probability normalization and invalid-input guards."""
    logits = torch.tensor([[3.0, 2.0, 1.0, 0.0, -2.0]])

    # Temperature scaling: lower temp sharpens, higher temp flattens
    p_low = logits_to_probs(logits, temperature=0.5)
    p_mid = logits_to_probs(logits, temperature=1.0)
    p_high = logits_to_probs(logits, temperature=2.0)
    for p in (p_low, p_mid, p_high):
        assert torch.isfinite(p).all()
        assert (p >= 0.0).all()
        assert torch.allclose(p.sum(dim=-1), torch.ones(1))
    assert p_low[0, 0] > p_mid[0, 0] > p_high[0, 0]

    # Top-k filtering keeps exactly k non-zero probabilities for distinct logits
    p_topk = logits_to_probs(logits, temperature=1.0, top_k=2)
    assert torch.allclose(p_topk.sum(dim=-1), torch.ones(1))
    assert (p_topk > 0).sum().item() == 2
    assert torch.all(p_topk[0, 2:] == 0.0)

    # Top-p (nucleus) filtering keeps minimal set with cumulative prob >= top_p
    p_base = logits_to_probs(logits, temperature=1.0)
    # Top 2 tokens in p_base: let's test top_p=0.85 vs very small top_p=1e-6
    p_topp = logits_to_probs(logits, temperature=1.0, top_p=0.85)
    assert torch.allclose(p_topp.sum(dim=-1), torch.ones(1))
    assert (p_topp > 0).sum().item() >= 1
    assert (p_topp > 0).sum().item() <= logits.size(-1)
    assert p_base[0, 0] < 0.85  # ensures nucleus includes at least 2 tokens
    assert (p_topp > 0).sum().item() >= 2

    # Even with tiny top_p, the highest-probability token is always kept (valid dist)
    p_tiny = logits_to_probs(logits, temperature=1.0, top_p=1e-6)
    assert torch.allclose(p_tiny.sum(dim=-1), torch.ones(1))
    assert (p_tiny > 0).sum().item() == 1
    assert p_tiny[0, 0] == 1.0

    # Combined top-k + top-p remains a valid normalized distribution
    p_combo = logits_to_probs(logits, temperature=0.8, top_k=3, top_p=0.9)
    assert torch.isfinite(p_combo).all()
    assert torch.allclose(p_combo.sum(dim=-1), torch.ones(1))

    # Invalid arguments and invalid logits must raise ValueError
    with pytest.raises(ValueError):
        logits_to_probs(logits, temperature=0.0)
    with pytest.raises(ValueError):
        logits_to_probs(logits, temperature=-1.0)
    with pytest.raises(ValueError):
        logits_to_probs(logits, top_k=0)
    with pytest.raises(ValueError):
        logits_to_probs(logits, top_p=0.0)
    with pytest.raises(ValueError):
        logits_to_probs(logits, top_p=1.5)
    with pytest.raises(ValueError):
        logits_to_probs(torch.full((1, 5), float("-inf")))
    with pytest.raises(ValueError):
        logits_to_probs(torch.tensor([[float("nan"), 1.0, 2.0]]))


def test_deterministic_greedy_and_seeded_reproducibility():
    """Greedy decoding matches step-by-step argmax; seeded sampling is reproducible."""
    torch.manual_seed(123)
    cfg = _small_config(block_size=12, vocab_size=20)
    model = GPTLanguageModel(cfg).eval()
    prompt = torch.tensor([[2, 5, 8]])

    # Greedy via do_sample=False and temperature=0.0 must match manual argmax loop
    g1 = model.generate(prompt, max_new_tokens=5, do_sample=False)
    g2 = model.generate(prompt, max_new_tokens=5, temperature=0.0)
    assert torch.equal(g1, g2)

    manual = prompt.clone()
    with torch.no_grad():
        for _ in range(5):
            next_tok = torch.argmax(model(manual)[:, -1, :], dim=-1, keepdim=True)
            manual = torch.cat((manual, next_tok), dim=1)
    assert torch.equal(g1, manual)

    # Reproducible sampling with seed (even with top_k and top_p)
    s1 = model.generate(prompt, max_new_tokens=8, temperature=0.9, top_k=6, top_p=0.9, seed=99)
    s2 = model.generate(prompt, max_new_tokens=8, temperature=0.9, top_k=6, top_p=0.9, seed=99)
    assert torch.equal(s1, s2)

    # sample_next_token respects do_sample=False
    logits = torch.tensor([[0.1, 2.5, 0.3], [1.9, 0.2, 0.4]])
    assert torch.equal(sample_next_token(logits, do_sample=False), torch.tensor([[1], [0]]))


def test_eos_stopping_behavior():
    """Generation stops early once all sequences emit eos_token_id."""
    cfg = _small_config(block_size=12, vocab_size=10)
    model = GPTLanguageModel(cfg).eval()
    eos_id = 4

    # Force lm_head bias/weights so token eos_id is always argmax
    with torch.no_grad():
        model.lm_head.weight.zero_()
        model.lm_head.weight[eos_id].fill_(1.0)
        model.ln_f.bias.fill_(1.0)

    prompt = torch.tensor([[1, 2]])
    out = model.generate(prompt, max_new_tokens=10, do_sample=False, eos_token_id=eos_id)
    assert out.shape == (1, 3)  # stopped immediately after emitting 1 EOS token
    assert out[0, -1].item() == eos_id
