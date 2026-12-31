# Transformer from Scratch (Modular)

Modular PyTorch implementation of the Encoder–Decoder Transformer (*Attention Is All You Need*, 2017) trained on a sequence-copying task.

## Structure

- `config.py`: Centralized hyperparameters and special token IDs (`TransformerConfig`)
- `model/`: `embeddings.py`, `attention.py`, `feedforward.py`, `encoder.py`, `decoder.py`, `transformer.py`
- `data/`: `copy_dataset.py` (sequence generation, disjoint splits, batch collation)
- `training/`: `scheduler.py` (Noam LR schedule), `checkpoint.py` (atomic checkpointing & resumption), `trainer.py` (training loop)
- `inference/`: `decoding.py` (autoregressive `greedy_decode`, `exact_accuracy`, `show_heatmap`)
- `tests/`: `test_transformer.py` (shape/mask checks), `test_checkpoint.py` (checkpoint/resume checks)
- `train.py`: Runs sanity checks, trains the model, saves checkpoints, and prints attention maps
- `evaluate.py`: Evaluates exact-match accuracy on unseen test sequences

## Usage

```bash
pip install -r requirements.txt
python train.py
```

### Checkpointing and Resuming Training

During training, checkpoints are saved atomically to `checkpoints/`:
- `checkpoints/last.pt`: Latest epoch state (model, optimizer, scheduler, epoch, step, loss, validation accuracy, config)
- `checkpoints/best.pt`: Best model based on validation exact-match accuracy

To resume interrupted training from a checkpoint:

```bash
python train.py --resume checkpoints/last.pt
```

### Decoding: Greedy vs. Beam Search

- **Greedy decoding (`greedy_decode`)**: At each decoding step, selects the single highest-probability token (`argmax`). Fast and simple, but cannot recover if an early token choice leads to a suboptimal full sequence.
- **Beam search (`beam_search_decode`)**: Maintains the top `beam_width` active hypotheses ranked by length-normalized cumulative log-probability (`log_prob / len ** length_penalty`). Completed hypotheses (those emitting `EOS`) are kept without further expansion. Setting `beam_width=1` matches greedy decoding. Currently supports batch size 1.

#### Comparison on the Copy Task (200 unseen sequences, `checkpoints/best.pt`)

| Method | Exact-Match Acc | Avg Time (ms/seq) | Avg Generated Length |
|--------|----------------:|------------------:|---------------------:|
| `greedy_decode` | 98.5% | 18.72 | 6.49 |
| `beam=1` | 98.5% | 18.34 | 6.49 |
| `beam=2` | 98.5% | 26.30 | 6.49 |
| `beam=4` | 98.5% | 30.65 | 6.49 |
| `beam=8` | 98.5% | 38.33 | 6.49 |

On this copy task checkpoint, larger beam widths did **not** improve exact-match accuracy over greedy decoding, while increasing decoding latency roughly 2× at `beam=8`.

### English-to-French Translation Data Pipeline

A separate translation data pipeline is provided under `data/` without changing the copy-task workflow:
- `data/tokenizer.py`: Unicode-aware regex `tokenize()` and JSON-serializable `Vocabulary` with special tokens `<pad>` (0), `<bos>` (1), `<eos>` (2), and `<unk>` (3). Supports `min_freq`, `max_size`, `token_to_id`, `id_to_token`, `encode` (with BOS/EOS and truncation), `decode`, `save`, and `load`.
- `data/translation_dataset.py`: `load_tsv_pairs()`, deterministic `split_translation_pairs()` (train/val/test), `TranslationDataset` (strictly aligned `tgt_in` / `tgt_out` with truncation to `max_len`), and `translation_collate()` (dynamic per-batch padding).
- `data/en_fr_sample.tsv`: A small 20-pair sample included for immediate local testing.

#### Recommended Public Dataset & Licensing
- **Dataset**: Tatoeba English–French sentence pairs packaged by ManyThings.org (`https://www.manythings.org/anki/fra-eng.zip`).
- **License**: CC BY 2.0 FR (Tatoeba Project; attribution required).
- **Preparation**:
  1. Download and extract `fra.txt` from the archive above into `transformer_from_scratch/data/fra.txt` (do not commit the full file).
  2. Start with a small subset (e.g., `load_tsv_pairs("data/fra.txt", max_pairs=5000)`).
  3. Split into train/val/test using `split_translation_pairs(pairs, train_ratio=0.8, val_ratio=0.1, seed=42)`.
  4. Build vocabularies from the **train** split only and persist them with `vocab.save(...)`.

---

## Decoder-Only GPT-Style Transformer (`gpt/`)

A separate, educational decoder-only GPT-style Transformer is implemented under `gpt/` alongside `train_gpt.py`, without modifying the existing encoder–decoder Transformer.

### Files

- `gpt/config.py`: `GPTConfig` hyperparameters (`vocab_size`, `block_size`, `d_model`, `n_heads`, `n_layers`, `d_ff`, `dropout`)
- `gpt/model.py`: `causal_self_attention`, `CausalSelfAttention`, `FeedForward` (GELU), `DecoderBlock` (Pre-LayerNorm + residuals), and `GPTLanguageModel` (token & learned positional embeddings, final LayerNorm, LM output projection, and `generate()`)
- `gpt/decoding.py`: `logits_to_probs` and `sample_next_token` supporting greedy decoding, temperature scaling, top-k filtering, and top-p (nucleus) filtering
- `gpt/data.py`: `CharTokenizer`, `SMALL_TEXT_CORPUS`, `shift_inputs_targets`, and `TextDataset`
- `train_gpt.py`: Next-token prediction training loop with cross-entropy loss and decoding strategy comparison
- `tests/test_gpt.py`: Unit and integration tests for tensor dimensions, causal masking, forward pass, backpropagation, probability normalization, deterministic greedy decoding, EOS stopping, and autoregressive generation

```bash
python train_gpt.py --max-steps 300
```

### Encoder–Decoder Transformer vs. Decoder-Only GPT

| Aspect | Encoder–Decoder Transformer (*Attention Is All You Need*) | Decoder-Only GPT |
|---|---|---|
| **Architecture** | Two stacks: an **Encoder** (bidirectional self-attention) and a **Decoder** (causal self-attention + cross-attention) | Single stack of **Decoder blocks** using only **causal self-attention** (no encoder, no cross-attention) |
| **Attention Masking** | Encoder uses padding mask (attends to all non-pad tokens); Decoder uses causal mask for self-attention plus cross-attention over encoder outputs | Every layer uses a lower-triangular **causal mask** so position *t* only attends to positions `<= t` |
| **Positional Encoding** | Fixed sinusoidal positional encodings | **Learned** positional embeddings (`nn.Embedding(block_size, d_model)`) |
| **Normalization & Activation** | Often Post-LN (`x + Sublayer(x)` then `LayerNorm`) and **ReLU** in FFN | **Pre-LayerNorm** (`x + Sublayer(LayerNorm(x))`), **Final LayerNorm** before LM head, and **GELU** in FFN |
| **Training Objective** | Conditional sequence-to-sequence (`src -> tgt_in -> tgt_out`) | **Next-token prediction** on a single shifted sequence (`inputs = tokens[:-1]`, `targets = tokens[1:]`) |
| **Primary Use Cases** | Machine translation, sequence copying, summarization (mapping an input sequence to an output sequence) | Autoregressive language modeling, text completion, and open-ended generation |

### GPT Decoding Strategies: Temperature, Top-k, and Top-p

- **Greedy decoding (`do_sample=False` or `temperature=0.0`)**: Always picks `argmax(logits)`. Fully deterministic and high-probability, but prone to repetitive loops in open-ended text.
- **Temperature sampling (`temperature > 0`)**: Divides logits by `T` before softmax (`logits / T`). Lower `T` (`< 1.0`, e.g., `0.5`) sharpens the distribution toward the most likely tokens (safer, more repetitive); higher `T` (`> 1.0`, e.g., `1.3`) flattens the distribution (more diverse/creative, higher risk of incoherent tokens).
- **Top-k sampling (`top_k`)**: Keeps only the `k` highest-scoring tokens and masks the rest to `-inf` before normalizing. Prevents sampling from the long tail of unlikely tokens, though a fixed `k` can be too narrow when many tokens are plausible or too broad when one token dominates.
- **Top-p / Nucleus sampling (`top_p`)**: Sorts tokens by probability and keeps the smallest prefix whose cumulative probability reaches `top_p` (always retaining at least the top token). Unlike fixed `top_k`, the candidate set size adapts dynamically to model confidence.
- **Reproducibility & EOS**: `GPTLanguageModel.generate()` accepts `seed` (using a local `torch.Generator`), `max_new_tokens`, and `eos_token_id` to stop early once all batch sequences emit EOS.

