# Repository Architecture

This repository contains two clean, separate Transformer implementations under `src/transformer/`:

1. **Encoder–Decoder Transformer** (*Attention Is All You Need*, 2017) for sequence-to-sequence tasks (copy task & English–French translation).
2. **Decoder-Only GPT-Style Transformer** for autoregressive next-token language modeling and text generation.

---

## Directory Layout

```text
Attention_is_all_you_need/
├── pyproject.toml
├── requirements.txt
├── src/transformer/
│   ├── config.py                   # TransformerConfig (copy-task hyperparameters & IDs)
│   ├── model/                      # Encoder-Decoder Transformer modules
│   │   ├── embeddings.py           # Sinusoidal PE + scaled token embeddings
│   │   ├── attention.py            # Scaled dot-product & MultiHeadAttention
│   │   ├── feedforward.py          # ReLU FFN & Post-LN AddNorm
│   │   ├── encoder.py              # EncoderBlock (self-attention + FFN)
│   │   ├── decoder.py              # DecoderBlock (masked self-attn + cross-attn + FFN)
│   │   └── transformer.py          # Full Transformer (encode / decode / masks)
│   ├── gpt/                        # Decoder-Only GPT modules
│   │   ├── config.py               # GPTConfig
│   │   ├── model.py                # CausalSelfAttention, FeedForward (GELU), DecoderBlock (Pre-LN), GPTLanguageModel
│   │   ├── decoding.py             # Greedy, Temperature, Top-k, Top-p normalization & sampling
│   │   └── data.py                 # CharTokenizer, SMALL_TEXT_CORPUS, shift_inputs_targets, TextDataset
│   ├── data/                       # Seq2Seq datasets & tokenizers
│   │   ├── copy_dataset.py         # Synthetic digit-copy dataset & collate
│   │   ├── tokenizer.py            # Unicode regex tokenizer & JSON Vocabulary
│   │   ├── translation_dataset.py  # Parallel TSV loader & dynamic padding collate
│   │   └── en_fr_sample.tsv        # 20-pair sample EN-FR dataset
│   ├── training/                   # Shared training utilities
│   │   ├── trainer.py              # Copy-task training loop
│   │   ├── evaluator.py            # Loss, token accuracy, exact-match accuracy
│   │   ├── checkpoint.py           # Atomic save/load/resume (weights_only=True)
│   │   ├── loss.py                 # LabelSmoothingCrossEntropy & build_criterion
│   │   ├── scheduler.py            # Noam learning rate schedule
│   │   ├── bleu.py                 # Smoothed corpus BLEU
│   │   ├── metrics.py              # CSV step/epoch logger
│   │   └── plotting.py             # Matplotlib training curve plots
│   └── inference/
│       └── decoding.py             # greedy_decode, beam_search_decode, exact_accuracy
├── scripts/
│   ├── train.py                    # Copy-task training & attention visualization
│   ├── evaluate.py                 # Copy-task checkpoint evaluation
│   ├── train_translation.py        # English-to-French translation training & eval
│   └── train_gpt.py                # GPT training & decoding strategy comparison
├── experiments/                    # Saved checkpoints and training logs/plots
├── docs/                           # Architecture, audits, experiments, roadmap, paper PDF
├── legacy/                         # Original monolithic transformer_from_scratch.py
└── tests/                          # 53 pytest unit & integration tests
```

---

## Architectural Comparison

### 1. Encoder–Decoder (`model/transformer.py`)
- **Input:** `src` `(B, S)` -> `InputLayer` (`embed * sqrt(d_model) + sinusoidal_pe`).
- **Encoder:** `N` `EncoderBlock`s with bidirectional `MultiHeadAttention` (padding mask `src != pad_id`), `ReLU` FFN, and **Post-LayerNorm** (`LayerNorm(x + Dropout(sub))`).
- **Decoder:** `N` `DecoderBlock`s with:
  1. Masked self-attention (`(tgt != pad_id) & tril`).
  2. Cross-attention (`Q = decoder`, `K, V = encoder memory`, `src_mask`).
  3. `ReLU` FFN, all with **Post-LayerNorm**.
- **Output:** `nn.Linear(d_model, tgt_vocab)`.

### 2. Decoder-Only GPT (`gpt/model.py`)
- **Input:** `idx` `(B, T)` -> `token_embedding(idx) + position_embedding(0..T-1)` (learned embeddings).
- **Decoder Stack:** `N` `DecoderBlock`s with **Pre-LayerNorm** and residual connections:
  - `x = x + attn(ln_1(x))` (`CausalSelfAttention` with registered lower-triangular mask buffer).
  - `x = x + ffn(ln_2(x))` (`Linear -> GELU -> Linear -> Dropout`).
- **Output:** Final `LayerNorm` (`ln_f`) -> `lm_head` `(B, T, vocab_size)`.
- **Generation:** `GPTLanguageModel.generate()` crops context to `block_size` and supports greedy (`do_sample=False` / `temperature=0.0`), temperature scaling, top-k, top-p (nucleus), `eos_token_id` stopping, and seeded `torch.Generator` reproducibility.
