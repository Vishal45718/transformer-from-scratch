"""Comprehensive pytest suite for the Transformer implementation."""
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from transformer.config import TransformerConfig
from transformer.data import CopyDataset, collate, make_splits
from transformer.inference import greedy_decode
from transformer.model import (
    DecoderBlock,
    EncoderBlock,
    InputLayer,
    MultiHeadAttention,
    Transformer,
    attention,
    sinusoidal_encoding,
)
from transformer.training import (
    load_checkpoint,
    noam_scheduler,
    save_checkpoint,
)


# ---------------------------------------------------------------------------
# 1. Positional encoding
# ---------------------------------------------------------------------------
class TestPositionalEncoding:
    @pytest.mark.parametrize("max_len,d_model", [(1, 8), (4, 8), (16, 64), (64, 128)])
    def test_output_shape(self, max_len: int, d_model: int) -> None:
        pe = sinusoidal_encoding(max_len, d_model)
        assert pe.shape == (max_len, d_model)
        assert torch.isfinite(pe).all()

    def test_deterministic(self) -> None:
        pe1 = sinusoidal_encoding(32, 64)
        pe2 = sinusoidal_encoding(32, 64)
        assert torch.equal(pe1, pe2)

    def test_sequence_length_handling(self) -> None:
        pe_long = sinusoidal_encoding(32, 16)
        pe_short = sinusoidal_encoding(10, 16)
        assert torch.allclose(pe_long[:10], pe_short)

        layer = InputLayer(vocab=13, d_model=16, dropout=0.0, max_len=32).eval()
        for seq_len in (1, 5, 32):
            ids = torch.randint(0, 10, (2, seq_len))
            out = layer(ids)
            assert out.shape == (2, seq_len, 16)
            assert torch.isfinite(out).all()


# ---------------------------------------------------------------------------
# 2. Scaled dot-product attention
# ---------------------------------------------------------------------------
class TestScaledDotProductAttention:
    def test_output_dimensions(self) -> None:
        torch.manual_seed(0)
        q = torch.randn(2, 3, 4)
        k = torch.randn(2, 5, 4)
        v = torch.randn(2, 5, 6)
        out, weights = attention(q, k, v)
        assert out.shape == (2, 3, 6)
        assert weights.shape == (2, 3, 5)

    def test_weights_sum_to_one(self) -> None:
        torch.manual_seed(1)
        q = torch.randn(4, 6, 8)
        k = torch.randn(4, 10, 8)
        v = torch.randn(4, 10, 8)
        _, weights = attention(q, k, v)
        assert torch.allclose(weights.sum(dim=-1), torch.ones(4, 6), atol=1e-6)

    def test_masked_positions_negligible(self) -> None:
        torch.manual_seed(2)
        q = torch.randn(2, 4, 8)
        k = torch.randn(2, 6, 8)
        v = torch.randn(2, 6, 8)
        mask = torch.tensor([
            [True, True, True, False, False, False],
            [True, True, False, False, False, False],
        ]).unsqueeze(1)  # (2, 1, 6)
        out, weights = attention(q, k, v, mask=mask)
        assert torch.allclose(weights.sum(dim=-1), torch.ones(2, 4), atol=1e-6)
        masked_weights = weights.masked_select(~mask.expand_as(weights))
        assert (masked_weights < 1e-6).all()
        assert torch.isfinite(out).all()
        assert torch.isfinite(weights).all()

    def test_no_nan_or_inf_large_values(self) -> None:
        q = torch.randn(2, 5, 32) * 10.0
        k = torch.randn(2, 5, 32) * 10.0
        v = torch.randn(2, 5, 32)
        out, weights = attention(q, k, v)
        assert torch.isfinite(out).all()
        assert torch.isfinite(weights).all()


# ---------------------------------------------------------------------------
# 3. Multi-head attention
# ---------------------------------------------------------------------------
class TestMultiHeadAttention:
    def test_split_and_output_shape(self) -> None:
        mha = MultiHeadAttention(d_model=64, n_heads=4)
        x = torch.randn(3, 7, 64)
        split = mha.split(x)
        assert split.shape == (3, 4, 7, 16)

        # Verify split -> transpose -> contiguous -> view recovers x exactly
        recombined = split.transpose(1, 2).contiguous().view(3, 7, 64)
        assert torch.equal(x, recombined)

        out = mha(x, x, x)
        assert out.shape == (3, 7, 64)
        assert mha.last_weights is not None
        assert mha.last_weights.shape == (3, 4, 7, 7)

    def test_masking(self) -> None:
        torch.manual_seed(3)
        mha = MultiHeadAttention(d_model=32, n_heads=4)
        q = torch.randn(2, 5, 32)
        k = torch.randn(2, 8, 32)
        v = torch.randn(2, 8, 32)
        mask = torch.ones(2, 1, 1, 8, dtype=torch.bool)
        mask[:, :, :, 5:] = False
        out = mha(q, k, v, mask=mask)
        assert out.shape == (2, 5, 32)
        assert mha.last_weights.shape == (2, 4, 5, 8)
        assert (mha.last_weights[:, :, :, 5:] < 1e-6).all()
        assert torch.isfinite(out).all()


# ---------------------------------------------------------------------------
# 4. Encoder
# ---------------------------------------------------------------------------
class TestEncoder:
    def test_output_dimensions(self) -> None:
        block = EncoderBlock(d_model=64, n_heads=4, d_ff=128, dropout=0.0).eval()
        x = torch.randn(2, 7, 64)
        mask = torch.ones(2, 1, 1, 7, dtype=torch.bool)
        out = block(x, mask)
        assert out.shape == (2, 7, 64)
        assert torch.isfinite(out).all()

    def test_padding_mask_behaviour(self) -> None:
        torch.manual_seed(4)
        model = Transformer(d_model=32, n_heads=4, d_ff=64, n_layers=2, dropout=0.0).eval()
        src = torch.tensor([[1, 2, 3, 4]])
        padded = torch.tensor([[1, 2, 3, 4, TransformerConfig.pad_id, TransformerConfig.pad_id]])
        with torch.no_grad():
            enc_unpadded = model.encode(src, model.make_src_mask(src))
            enc_padded = model.encode(padded, model.make_src_mask(padded))
        assert torch.allclose(enc_unpadded, enc_padded[:, :4, :], atol=1e-5)


# ---------------------------------------------------------------------------
# 5. Decoder
# ---------------------------------------------------------------------------
class TestDecoder:
    def test_causal_masking(self) -> None:
        torch.manual_seed(5)
        model = Transformer(d_model=32, n_heads=4, d_ff=64, n_layers=2, dropout=0.0).eval()
        src = torch.tensor([[1, 2, 3, 4]])
        t1 = torch.tensor([[TransformerConfig.bos_id, 1, 2, 3]])
        t2 = torch.tensor([[TransformerConfig.bos_id, 1, 2, 9]])
        with torch.no_grad():
            o1 = model(src, t1)
            o2 = model(src, t2)
        assert torch.allclose(o1[:, :3, :], o2[:, :3, :], atol=1e-5)

        # Verify upper triangle of self-attention weights is zero
        for block in model.decoder:
            w = block.self_attn.last_weights
            upper = torch.triu(torch.ones(4, 4, dtype=torch.bool), diagonal=1)
            assert (w[:, :, upper] < 1e-6).all()

    def test_cross_attention_dimensions(self) -> None:
        block = DecoderBlock(d_model=64, n_heads=4, d_ff=128, dropout=0.0).eval()
        y = torch.randn(2, 5, 64)
        memory = torch.randn(2, 9, 64)
        tgt_mask = torch.ones(5, 5, dtype=torch.bool).tril()[None, None, :, :]
        src_mask = torch.ones(2, 1, 1, 9, dtype=torch.bool)
        out = block(y, memory, tgt_mask, src_mask)
        assert out.shape == (2, 5, 64)
        assert block.cross_attn.last_weights.shape == (2, 4, 5, 9)


# ---------------------------------------------------------------------------
# 6. Complete Transformer
# ---------------------------------------------------------------------------
class TestTransformer:
    def test_forward_backward_gradients_and_stability(self) -> None:
        torch.manual_seed(6)
        cfg = TransformerConfig()
        model = Transformer(
            vocab=cfg.vocab_size,
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            d_ff=cfg.d_ff,
            n_layers=cfg.n_layers,
            dropout=cfg.dropout,
            pad_id=cfg.pad_id,
            max_pe_len=cfg.max_pe_len,
        )
        src, tgt_in, tgt_out = collate([(1, 2, 3, 4), (5, 6, 7)])
        logits = model(src, tgt_in)
        assert logits.shape == (2, tgt_in.size(1), cfg.vocab_size)
        assert torch.isfinite(logits).all()

        criterion = nn.CrossEntropyLoss(ignore_index=cfg.pad_id)
        loss = criterion(logits.reshape(-1, cfg.vocab_size), tgt_out.reshape(-1))
        assert torch.isfinite(loss)

        model.zero_grad()
        loss.backward()

        has_grad = False
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"Missing gradient for {name}"
                assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"
                if param.grad.abs().sum() > 0:
                    has_grad = True
        assert has_grad, "Expected at least one parameter with non-zero gradient"


# ---------------------------------------------------------------------------
# 7. Checkpointing
# ---------------------------------------------------------------------------
class TestCheckpointing:
    def test_save_reload_prediction_consistency(self, tmp_path: Path) -> None:
        torch.manual_seed(7)
        cfg = TransformerConfig()
        model = Transformer(
            vocab=cfg.vocab_size,
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            d_ff=cfg.d_ff,
            n_layers=cfg.n_layers,
            dropout=cfg.dropout,
            pad_id=cfg.pad_id,
            max_pe_len=cfg.max_pe_len,
        )
        opt = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
        sched = noam_scheduler(opt, cfg.d_model, cfg.warmup_steps)

        src, _, _ = collate([(3, 7, 2, 9, 4), (1, 5, 8)])
        model.eval()
        with torch.no_grad():
            preds_before = greedy_decode(model, src)

        ckpt = tmp_path / "model.pt"
        save_checkpoint(
            ckpt, model=model, optimizer=opt, scheduler=sched,
            epoch=1, step=10, loss=0.5, val_acc=0.2, cfg=cfg,
        )

        reloaded = Transformer(
            vocab=cfg.vocab_size,
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            d_ff=cfg.d_ff,
            n_layers=cfg.n_layers,
            dropout=cfg.dropout,
            pad_id=cfg.pad_id,
            max_pe_len=cfg.max_pe_len,
        )
        load_checkpoint(ckpt, model=reloaded, device="cpu")
        reloaded.eval()
        with torch.no_grad():
            preds_after = greedy_decode(reloaded, src)
        assert torch.equal(preds_before, preds_after)


# ---------------------------------------------------------------------------
# 8. Dataset
# ---------------------------------------------------------------------------
class TestDataset:
    def test_bos_eos_padding_and_alignment(self) -> None:
        cfg = TransformerConfig()
        seqs = [(3, 7, 2, 9, 4), (1, 5)]
        src, tgt_in, tgt_out = collate(
            seqs, pad_id=cfg.pad_id, bos_id=cfg.bos_id, eos_id=cfg.eos_id
        )

        # Max len is 5
        assert src.shape == (2, 5)
        assert tgt_in.shape == (2, 6)
        assert tgt_out.shape == (2, 6)

        # Row 0 (length 5, no padding)
        assert src[0].tolist() == [3, 7, 2, 9, 4]
        assert tgt_in[0].tolist() == [cfg.bos_id, 3, 7, 2, 9, 4]
        assert tgt_out[0].tolist() == [3, 7, 2, 9, 4, cfg.eos_id]

        # Row 1 (length 2, padded with 3 pad tokens)
        assert src[1].tolist() == [1, 5, cfg.pad_id, cfg.pad_id, cfg.pad_id]
        assert tgt_in[1].tolist() == [cfg.bos_id, 1, 5, cfg.pad_id, cfg.pad_id, cfg.pad_id]
        assert tgt_out[1].tolist() == [1, 5, cfg.eos_id, cfg.pad_id, cfg.pad_id, cfg.pad_id]

    def test_dataset_and_splits_disjoint(self) -> None:
        train, test = make_splits(n_train=100, n_test=20, seed=0)
        assert len(train) == 100
        assert len(test) == 20
        assert set(train).isdisjoint(set(test))

        ds = CopyDataset(train)
        assert len(ds) == 100
        assert ds[0] == train[0]
