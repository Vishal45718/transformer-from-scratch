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
