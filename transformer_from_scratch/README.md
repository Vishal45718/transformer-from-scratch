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
