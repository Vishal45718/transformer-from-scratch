# Transformer from Scratch (Modular)

Modular PyTorch implementation of the Encoder–Decoder Transformer (*Attention Is All You Need*, 2017) trained on a sequence-copying task.

## Structure

- `config.py`: Centralized hyperparameters and special token IDs (`TransformerConfig`)
- `model/`: `embeddings.py`, `attention.py`, `feedforward.py`, `encoder.py`, `decoder.py`, `transformer.py`
- `data/`: `copy_dataset.py` (sequence generation, disjoint splits, batch collation)
- `training/`: `scheduler.py` (Noam LR schedule), `trainer.py` (training loop)
- `inference/`: `decoding.py` (autoregressive `greedy_decode`, `exact_accuracy`, `show_heatmap`)
- `tests/`: `test_transformer.py` (shape, scaling, and mask sanity checks)
- `train.py`: Runs sanity checks, trains the model, prints before/after samples and attention maps
- `evaluate.py`: Evaluates exact-match accuracy on unseen test sequences

## Usage

```bash
pip install -r requirements.txt
python train.py
```
