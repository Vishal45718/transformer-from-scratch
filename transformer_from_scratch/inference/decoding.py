"""Autoregressive greedy decoding, evaluation, and attention heatmaps."""
from typing import List, Sequence, Tuple

import torch

from config import TransformerConfig
from data.copy_dataset import collate
from model.transformer import Transformer


@torch.no_grad()
def greedy_decode(
    model: Transformer,
    src: torch.Tensor,
    max_new: int = TransformerConfig.max_len + 1,
    bos_id: int = TransformerConfig.bos_id,
    eos_id: int = TransformerConfig.eos_id,
    pad_id: int = TransformerConfig.pad_id,
) -> torch.Tensor:
    """Autoregressive inference: feed the model its own previous outputs."""
    model.eval()
    src_mask = model.make_src_mask(src)
    memory = model.encode(src, src_mask)
    ys = torch.full((src.size(0), 1), bos_id, dtype=torch.long, device=src.device)
    done = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
    for _ in range(max_new):
        next_id = model.decode(ys, memory, src_mask)[:, -1].argmax(-1)
        next_id = next_id.masked_fill(done, pad_id)
        ys = torch.cat([ys, next_id[:, None]], dim=1)
        done |= next_id == eos_id
        if done.all():
            break
    return ys[:, 1:]  # drop BOS


def trim(
    ids: Sequence[int],
    eos_id: int = TransformerConfig.eos_id,
    pad_id: int = TransformerConfig.pad_id,
) -> List[int]:
    """Strip EOS/PAD and everything after."""
    out: List[int] = []
    for t in ids:
        if t in (eos_id, pad_id):
            break
        out.append(t)
    return out


def exact_accuracy(
    model: Transformer,
    seqs: Sequence[Tuple[int, ...]],
    cfg: TransformerConfig = TransformerConfig(),
) -> float:
    """Compute exact-match sequence accuracy using autoregressive greedy decoding."""
    correct = 0
    for i in range(0, len(seqs), 200):
        batch = seqs[i : i + 200]
        preds = greedy_decode(
            model,
            collate(batch, pad_id=cfg.pad_id, bos_id=cfg.bos_id, eos_id=cfg.eos_id)[0],
            max_new=cfg.max_len + 1,
            bos_id=cfg.bos_id,
            eos_id=cfg.eos_id,
            pad_id=cfg.pad_id,
        ).tolist()
        correct += sum(
            trim(p, eos_id=cfg.eos_id, pad_id=cfg.pad_id) == list(s)
            for p, s in zip(preds, batch)
        )
    return correct / len(seqs)


def show_samples(model: Transformer, seqs: Sequence[Tuple[int, ...]]) -> None:
    """Print input vs. predicted output for sample sequences."""
    for s in seqs:
        pred = trim(greedy_decode(model, collate([s])[0])[0].tolist())
        print(f"  input  {list(s)}\n  output {pred}  {'OK' if pred == list(s) else 'WRONG'}")


def show_heatmap(
    weights: torch.Tensor,
    row_labels: Sequence[int],
    col_labels: Sequence[int],
    bos_id: int = TransformerConfig.bos_id,
    eos_id: int = TransformerConfig.eos_id,
) -> None:
    """Print an ASCII attention weight matrix."""
    names = {bos_id: "<s>", eos_id: "</s>"}
    print("      " + "".join(f"{names.get(c, c):>5}" for c in col_labels))
    for label, row in zip(row_labels, weights.tolist()):
        print(f"{str(names.get(label, label)):>5} " + "".join(f"{w:5.2f}" for w in row))
