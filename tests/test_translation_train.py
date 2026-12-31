"""Tests for separate src/tgt vocab support in Transformer and BLEU scoring."""
import torch

from transformer.model import Transformer
from transformer.training import compute_bleu


def test_transformer_separate_src_tgt_vocab() -> None:
    model = Transformer(
        src_vocab=25,
        tgt_vocab=40,
        d_model=16,
        n_heads=2,
        d_ff=32,
        n_layers=1,
        dropout=0.0,
        pad_id=0,
        max_pe_len=16,
    ).eval()
    src = torch.randint(1, 25, (2, 5))
    tgt = torch.randint(1, 40, (2, 6))
    with torch.no_grad():
        logits = model(src, tgt)
    assert logits.shape == (2, 6, 40)


def test_compute_bleu_scores() -> None:
    refs = [["bonjour", "le", "monde", "."]]
    perfect = compute_bleu(refs, refs)
    assert 0.99 <= perfect <= 1.0

    wrong = compute_bleu(refs, [["chat", "noir", "table", "xyz"]], smooth=False)
    assert wrong == 0.0

    empty_hyp = compute_bleu(refs, [[]])
    assert empty_hyp == 0.0
