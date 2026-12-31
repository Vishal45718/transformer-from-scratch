# Final Engineering Audit

**Repository:** `Attention_is_all_you_need` (`transformer_from_scratch/`)  
**Environment Audited:** Python 3.14.4, PyTorch `2.16.0+cu132` (CPU execution), pytest `9.2.0`

---

## 1. Completed Features

| # | Area | Implementation | Status |
|---|---|---|---|
| 1 | Original Encoder–Decoder Transformer | `transformer_from_scratch/model/` (`embeddings.py`, `attention.py`, `feedforward.py`, `encoder.py`, `decoder.py`, `transformer.py`) | **Complete** |
| 2 | Copy-task training | `train.py`, `config.py`, `data/copy_dataset.py`, `training/trainer.py`, `training/scheduler.py` | **Complete** |
| 3 | Checkpoint saving & resumption | `training/checkpoint.py` (atomic `os.replace`, `weights_only=True`, `last.pt` / `best.pt`, `resume_training`) | **Complete** |
| 4 | Greedy decoding | `inference/decoding.py` (`greedy_decode`) & `gpt/decoding.py` (`do_sample=False` / `temperature=0.0`) | **Complete** |
| 5 | Beam search | `inference/decoding.py` (`beam_search_decode` with length penalty and EOS stopping) | **Complete** (batch size 1 only) |
| 6 | Label smoothing | `training/loss.py` (`LabelSmoothingCrossEntropy`, `build_criterion`) | **Complete** |
| 7 | Translation data pipeline | `data/tokenizer.py` (`tokenize`, `Vocabulary`), `data/translation_dataset.py` (`load_tsv_pairs`, `split_translation_pairs`, `TranslationDataset`, `translation_collate`), `data/en_fr_sample.tsv` | **Complete** |
| 8 | Translation training & inference | `train_translation.py` (`translate_sentence`, `evaluate_translation`), `training/bleu.py` (`compute_bleu`) | **Complete** |
| 9 | Decoder-only GPT | `gpt/` (`config.py`, `model.py`, `data.py`, `decoding.py`), `train_gpt.py` | **Complete** |
| 10 | Text generation strategies | Greedy, Temperature, Top-k, Top-p (nucleus), `eos_token_id` stopping, `seed` via local `torch.Generator` | **Complete** |
| 11 | Modern Transformer components (in `gpt/`) | Pre-LayerNorm, GELU activation, learned positional embeddings, final LayerNorm before LM head | **Partial** (see Incomplete Features below) |

---

## 2. Incomplete / Unimplemented Features

- **Modern LLM optimizations not implemented:**
  - KV caching for incremental autoregressive decoding (both `greedy_decode` and `GPTLanguageModel.generate` recompute over the context window at each step).
  - Rotary Position Embeddings (RoPE), RMSNorm, SwiGLU, Grouped-Query Attention (GQA) / Multi-Query Attention (MQA).
  - Subword tokenization (BPE / WordPiece / SentencePiece); currently uses digit/regex-word (`Vocabulary`) and character-level (`CharTokenizer`) tokenizers.
- **Batched beam search:** `beam_search_decode` raises `ValueError` for `batch_size > 1`.
- **Full translation corpus:** Only the 20-pair `data/en_fr_sample.tsv` is included in-repo; large-scale Tatoeba (`fra.txt`) training is documented but not bundled.
- **GPT checkpointing:** `train_gpt.py` trains and evaluates in-memory without saving `.pt` checkpoints to disk.

---

## 3. Verification & Test Results

- **Full unit & integration suite (`python -m pytest -v`):** **53 passed in 6.33s** (`0` failed, `0` skipped) across:
  - `tests/test_beam_search.py` (5 passed)
  - `tests/test_checkpoint.py` (1 passed)
  - `tests/test_gpt.py` (8 passed)
  - `tests/test_label_smoothing.py` (9 passed)
  - `tests/test_suite.py` (20 passed)
  - `tests/test_translation.py` (8 passed)
  - `tests/test_translation_train.py` (2 passed)
- **Evaluation smoke tests (`evaluate.py`):**
  - `checkpoints/best.pt`: `val_loss=0.0180`, `token_acc=99.6%`, `exact_match_acc=97.2%` (1,000 test seqs).
  - `checkpoints_ls01/best.pt`: `val_loss=0.1131`, `token_acc=99.9%`, `exact_match_acc=98.9%` (1,000 test seqs).
- **Training smoke tests:**
  - Copy task (`train.py --epochs 1` to `/tmp/smoke_copy_*`): `train_loss=0.3408`, `val_loss=0.0315`, `token_acc=99.3%`, `exact_match=94.6%`.
  - Translation (`train_translation.py --epochs 2` to `/tmp/smoke_trans_*`): completed in `0.80s`, `val_loss=4.0055`, `bleu=0.021`.
  - GPT (`train_gpt.py --max-steps 300 --max-new-tokens 100`): `train_loss` dropped from `3.8917` to `0.7245`; all 5 decoding strategies generated outputs cleanly.
- **Inference smoke test (10 test sequences on `checkpoints/best.pt`):**
  - `greedy_decode`: `10/10` exact match.
  - `beam_search_decode(beam_width=4)`: `10/10` exact match.

---

## 4. Technical Audit Findings

- **Broken imports:** None when running from `transformer_from_scratch/` via `python -m pytest` or `python <script>.py`. Running bare `pytest` without `PYTHONPATH=.` fails test collection because `tests/` imports top-level modules (`config`, `model`, `data`, `gpt`).
- **Unused / legacy code:** Root `transformer_from_scratch.py` is the original monolithic script superseded by the modular `transformer_from_scratch/` package. `PROJECT_AUDIT.md` at repo root documents that pre-refactor script.
- **Tensor shapes & masking:** Verified across all 53 tests; causal masks strictly zero upper-triangular attention weights and prevent future-token leakage.
- **Numerical stability:**
  - `LabelSmoothingCrossEntropy` uses `F.log_softmax` and ignores `PAD` tokens cleanly (including all-PAD batches).
  - `gpt/decoding.py` validates `temperature > 0`, `top_k >= 1`, `top_p in (0, 1]`, clamps/renormalizes probabilities, and guards against `NaN`/`-inf` rows.
  - *Minor edge case:* `model/attention.py:attention()` does not guard against an all-`False` mask row (all `-inf` scores would produce `NaN` in `F.softmax`).
- **Device compatibility:** All modular entrypoints (`train.py`, `evaluate.py`, `train_translation.py`, `train_gpt.py`, `greedy_decode`, `beam_search_decode`, `GPTLanguageModel.generate`) propagate `device` correctly.
- **Reproducibility:** Seeds are fixed in `TransformerConfig` (`data_seed=0`, `train_seed=42`), `GPTConfig` (`seed=42`), and `GPTLanguageModel.generate(seed=...)` uses a local `torch.Generator`.
- **Documentation accuracy:** `transformer_from_scratch/README.md` accurately reflects both the Encoder–Decoder and GPT implementations.
