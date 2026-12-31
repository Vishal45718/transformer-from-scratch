"""Tests for English-to-French tokenization, vocabulary, dataset, and dynamic padding."""
from pathlib import Path

import pytest
import torch

from transformer.data import (
    BOS_ID,
    BOS_TOKEN,
    EOS_ID,
    EOS_TOKEN,
    PAD_ID,
    PAD_TOKEN,
    SPECIAL_TOKENS,
    TranslationDataset,
    UNK_ID,
    UNK_TOKEN,
    Vocabulary,
    load_tsv_pairs,
    split_translation_pairs,
    tokenize,
    translation_collate,
)
from transformer.model import Transformer


class TestTokenizerAndVocabulary:
    def test_tokenize_english_and_french(self) -> None:
        assert tokenize("Hello, world!") == ["hello", ",", "world", "!"]
        assert tokenize("J'aime l'été.") == ["j", "'", "aime", "l", "'", "été", "."]

    def test_special_tokens_present(self) -> None:
        vocab = Vocabulary()
        assert vocab.pad_id == PAD_ID
        assert vocab.bos_id == BOS_ID
        assert vocab.eos_id == EOS_ID
        assert vocab.unk_id == UNK_ID
        for tok in SPECIAL_TOKENS:
            assert vocab.id_to_token(vocab.token_to_id(tok)) == tok

    def test_build_min_freq_and_max_size(self) -> None:
        sents = [["a", "b", "c"], ["a", "b"], ["a", "d"]]
        vocab = Vocabulary.build(sents, min_freq=2)
        assert vocab.token_to_id("a") != UNK_ID
        assert vocab.token_to_id("b") != UNK_ID
        assert vocab.token_to_id("c") == UNK_ID
        assert vocab.token_to_id("d") == UNK_ID

        capped = Vocabulary.build(sents, min_freq=1, max_size=5)
        assert len(capped) == 5  # 4 special tokens + top 1 ("a")
        assert capped.token_to_id("a") != UNK_ID

    def test_token_id_conversion_and_unk(self) -> None:
        vocab = Vocabulary.build([["hello", "world"]])
        wid = vocab.token_to_id("hello")
        assert vocab.id_to_token(wid) == "hello"
        assert vocab.token_to_id("unknownword") == UNK_ID
        assert vocab.id_to_token(9999) == UNK_TOKEN
        assert vocab.decode([BOS_ID, wid, UNK_ID, EOS_ID], skip_special=True) == ["hello"]
        assert vocab.decode([BOS_ID, wid, EOS_ID], skip_special=False) == [
            BOS_TOKEN, "hello", EOS_TOKEN
        ]

    def test_save_and_reload_vocab(self, tmp_path: Path) -> None:
        vocab = Vocabulary.build([["bonjour", "le", "monde", "été", "français"]])
        path = tmp_path / "vocab.json"
        vocab.save(path)
        reloaded = Vocabulary.load(path)
        assert len(reloaded) == len(vocab)
        assert reloaded.itos == vocab.itos
        assert reloaded.stoi == vocab.stoi
        assert reloaded.token_to_id("français") == vocab.token_to_id("français")

    def test_truncation_respects_max_len(self) -> None:
        vocab = Vocabulary.build([["one", "two", "three", "four", "five", "six"]])
        encoded = vocab.encode(
            ["one", "two", "three", "four", "five", "six"],
            add_bos=True,
            add_eos=True,
            max_len=5,
        )
        assert len(encoded) == 5
        assert encoded[0] == BOS_ID
        assert encoded[-1] == EOS_ID


class TestTranslationDataset:
    def test_load_sample_and_split(self) -> None:
        sample_path = Path(__file__).parent.parent / "src" / "transformer" / "data" / "en_fr_sample.tsv"
        pairs = load_tsv_pairs(sample_path)
        assert len(pairs) == 20
        train, val, test = split_translation_pairs(pairs, train_ratio=0.7, val_ratio=0.15, seed=0)
        assert len(train) == 14
        assert len(val) == 3
        assert len(test) == 3
        assert len(train) + len(val) + len(test) == len(pairs)

    def test_alignment_truncation_and_dynamic_padding(self) -> None:
        pairs = [
            ("one two three four five", "un deux trois quatre cinq"),
            ("hi", "salut"),
        ]
        src_vocab = Vocabulary.build([tokenize(en) for en, _ in pairs])
        tgt_vocab = Vocabulary.build([tokenize(fr) for _, fr in pairs])

        ds = TranslationDataset(pairs, src_vocab, tgt_vocab, max_len=4)
        s0, ti0, to0 = ds[0]
        assert len(s0) == 4 and s0[-1] == EOS_ID
        assert len(ti0) == 4 and ti0[0] == BOS_ID
        assert len(to0) == 4 and to0[-1] == EOS_ID
        assert ti0[1:] == to0[:-1]

        s1, ti1, to1 = ds[1]
        assert len(s1) == 2 and s1[-1] == EOS_ID
        assert ti1[0] == BOS_ID and to1[-1] == EOS_ID
        assert ti1[1:] == to1[:-1]

        src, tgt_in, tgt_out = translation_collate([ds[0], ds[1]], pad_id=PAD_ID)
        assert src.shape == (2, 4)
        assert tgt_in.shape == (2, 4)
        assert tgt_out.shape == (2, 4)
        assert src[1, 2:].tolist() == [PAD_ID, PAD_ID]
        assert tgt_in[1, 2:].tolist() == [PAD_ID, PAD_ID]
        assert tgt_out[1, 2:].tolist() == [PAD_ID, PAD_ID]

        # Verify direct compatibility with the existing Transformer model
        model = Transformer(
            vocab=max(len(src_vocab), len(tgt_vocab)),
            d_model=16,
            n_heads=2,
            d_ff=32,
            n_layers=1,
            dropout=0.0,
            pad_id=PAD_ID,
            max_pe_len=16,
        ).eval()
        with torch.no_grad():
            logits = model(src, tgt_in)
        assert logits.shape == (2, 4, max(len(src_vocab), len(tgt_vocab)))
