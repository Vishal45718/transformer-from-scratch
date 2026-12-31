"""Tests for beam search decoding correctness and EOS handling."""
import pytest
import torch

from transformer.config import TransformerConfig
from transformer.data import collate
from transformer.inference import beam_search_decode, greedy_decode, trim
from transformer.model import Transformer


class TestBeamSearchDecoding:
    def test_beam_width_1_matches_greedy(self) -> None:
        torch.manual_seed(0)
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
        ).eval()

        for seq in [(3, 7, 2, 9, 4), (1, 5, 8), (0, 9, 2, 4, 6, 1, 3)]:
            src, _, _ = collate([seq])
            greedy = greedy_decode(
                model, src, max_new=cfg.max_len + 1,
                bos_id=cfg.bos_id, eos_id=cfg.eos_id, pad_id=cfg.pad_id,
            )
            beam1 = beam_search_decode(
                model, src, beam_width=1, max_new=cfg.max_len + 1,
                bos_id=cfg.bos_id, eos_id=cfg.eos_id, pad_id=cfg.pad_id,
                length_penalty=0.0,
            )
            assert trim(beam1[0].tolist(), cfg.eos_id, cfg.pad_id) == trim(
                greedy[0].tolist(), cfg.eos_id, cfg.pad_id
            )

    def test_respects_max_new_length(self) -> None:
        torch.manual_seed(1)
        model = Transformer(d_model=16, n_heads=2, d_ff=32, n_layers=1, dropout=0.0).eval()
        src, _, _ = collate([(1, 2, 3, 4)])
        out = beam_search_decode(model, src, beam_width=4, max_new=5)
        assert out.shape[0] == 1
        assert out.shape[1] <= 5

    def test_rejects_batch_size_gt_1(self) -> None:
        model = Transformer(d_model=16, n_heads=2, d_ff=32, n_layers=1, dropout=0.0).eval()
        src, _, _ = collate([(1, 2, 3), (4, 5, 6)])
        with pytest.raises(ValueError, match="batch size 1"):
            beam_search_decode(model, src, beam_width=2)

    def test_rejects_invalid_beam_width(self) -> None:
        model = Transformer(d_model=16, n_heads=2, d_ff=32, n_layers=1, dropout=0.0).eval()
        src, _, _ = collate([(1, 2, 3)])
        with pytest.raises(ValueError, match="beam_width"):
            beam_search_decode(model, src, beam_width=0)

    def test_eos_stops_expansion(self) -> None:
        """Completed hypothesis emitting EOS must not grow further."""
        cfg = TransformerConfig()
        model = Transformer(d_model=16, n_heads=2, d_ff=32, n_layers=1, dropout=0.0).eval()
        # Bias output layer to always emit EOS strongly
        with torch.no_grad():
            model.out.weight.zero_()
            model.out.bias.fill_(-10.0)
            model.out.bias[cfg.eos_id] = 10.0

        src, _, _ = collate([(1, 2, 3)])
        out = beam_search_decode(
            model, src, beam_width=4, max_new=8,
            bos_id=cfg.bos_id, eos_id=cfg.eos_id, pad_id=cfg.pad_id,
        )
        assert out[0].tolist() == [cfg.eos_id]
