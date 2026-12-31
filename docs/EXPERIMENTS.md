# Experiments & Observed Results

All metrics below were directly observed from existing logs, `evaluate.py` runs, and smoke/training runs executed during the audit.

---

## 1. Copy Task (Encoder–Decoder Transformer)

- **Task:** Copy random digit sequences of length `3..10` (`vocab_size=13`, `40,000` train / `1,000` unseen test sequences, `d_model=64`, `n_heads=4`, `d_ff=128`, `n_layers=2`, `169,933` parameters).

### Logged Runs (`experiments/copy_task/logs/` vs `experiments/label_smoothing/logs/`)

| Run | Label Smoothing | Epoch | Train Loss | Val Loss | Token Acc | Exact-Match Acc |
|---|---:|---:|---:|---:|---:|---:|
| Baseline (`experiments/copy_task/checkpoints/best.pt`) | `0.0` | 1 | 0.3408 | 0.0315 | 99.3% | 94.6% |
| Baseline (`experiments/copy_task/checkpoints/best.pt`) | `0.0` | 2 | 0.0147 | 0.0180 | 99.6% | **97.2%** |
| Label Smoothed (`experiments/label_smoothing/checkpoints/best.pt`) | `0.1` | 1 | 0.8194 | 0.1131 | 99.9% | **98.9%** |
| Label Smoothed (`experiments/label_smoothing/checkpoints/best.pt`) | `0.1` | 2 | 0.5767 | 0.1207 | 99.7% | 97.8% |

- **Inference check (first 10 test sequences on `experiments/copy_task/checkpoints/best.pt`):**
  - `greedy_decode`: `10/10` exact match.
  - `beam_search_decode(beam_width=4)`: `10/10` exact match.

---

## 2. English-to-French Translation (`scripts/train_translation.py`)

- **Dataset:** `src/transformer/data/en_fr_sample.tsv` (`20` pairs: `16` train / `2` val / `2` test; `src_vocab=53`, `tgt_vocab=58`, `178,298` parameters).
- **2-epoch smoke run:** Completed in `0.80s` (`val_loss=4.0055`, `bleu=0.021`).
- **30-epoch logged run (`experiments/translation/logs/epoch_metrics.csv`):** `train_loss` reached `0.2400–0.4701`, while `val_loss` increased to `6.70` (`token_acc=13.3%`, `exact_match=0.0%`), reflecting expected overfitting on a 16-pair toy split.

---

## 3. Decoder-Only GPT (`train_gpt.py`)

- **Corpus:** Built-in `SMALL_TEXT_CORPUS` (`vocab_size=48`, `block_size=64`, `d_model=64`, `n_heads=4`, `n_layers=3`, `d_ff=256`, `160,320` parameters, CPU).
- **300-step training run:**
  - Step `1/300`: `train_loss=3.8917`, `val_loss=3.6803`
  - Step `50/300`: `train_loss=2.2381`, `val_loss=2.5488`
  - Step `150/300`: `train_loss=1.5104`, `val_loss=2.8303`
  - Step `300/300`: `train_loss=0.7245`, `val_loss=3.6847`
- **Decoding strategy comparison (prompt `"First Citizen:\nB"`, `max_new_tokens=100`, `seed=42`):**
  - **Greedy (`do_sample=False`):** Deterministic, exhibits character repetition (`toooooood.`).
  - **Temperature (`T=0.5`):** Coherent, stays close to training vocabulary (`Caius Marcius his chief enemy`).
  - **Temperature (`T=1.3`):** Higher diversity with more character-level noise (`peakimy, butretuler spaking g tod`).
  - **Top-k (`T=0.8, k=5`):** Restricts sampling to top 5 characters per step.
  - **Top-p (`T=0.8, p=0.9`):** Dynamically adapts candidate set size, preserving dialogue formatting.

---

## 4. Commands to Reproduce

Run all commands from the repository root (using the project `.venv`):

```bash
# 1. Full test suite (53 tests)
.venv/bin/python -m pytest -v

# 2. Evaluate existing copy-task checkpoints
.venv/bin/python scripts/evaluate.py --checkpoint experiments/copy_task/checkpoints/best.pt
.venv/bin/python scripts/evaluate.py --checkpoint experiments/label_smoothing/checkpoints/best.pt

# 3. Copy-task training (baseline & label smoothing)
.venv/bin/python scripts/train.py
.venv/bin/python scripts/train.py --label-smoothing 0.1 --checkpoint-dir experiments/label_smoothing/checkpoints --log-dir experiments/label_smoothing/logs

# 4. Translation training (sample TSV)
.venv/bin/python scripts/train_translation.py --epochs 30

# 5. Decoder-only GPT training & decoding strategy comparison
.venv/bin/python scripts/train_gpt.py --max-steps 300 --max-new-tokens 100
```
