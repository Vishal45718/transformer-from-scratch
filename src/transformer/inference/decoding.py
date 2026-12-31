"""Autoregressive greedy decoding, evaluation, and attention heatmaps."""
from typing import List, Sequence, Tuple

import torch
import torch.nn.functional as F

from transformer.config import TransformerConfig
from transformer.data.copy_dataset import collate
from transformer.model.transformer import Transformer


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


@torch.no_grad()
def beam_search_decode(
    model: Transformer,
    src: torch.Tensor,
    beam_width: int = 4,
    max_new: int = TransformerConfig.max_len + 1,
    bos_id: int = TransformerConfig.bos_id,
    eos_id: int = TransformerConfig.eos_id,
    pad_id: int = TransformerConfig.pad_id,
    length_penalty: float = 0.6,
) -> torch.Tensor:
    """Autoregressive beam search decoding for batch size 1.

    Returns tensor of shape (1, L) containing the best hypothesis without BOS.
    """
    if src.size(0) != 1:
        raise ValueError(f"beam_search_decode only supports batch size 1, got {src.size(0)}")
    if beam_width < 1:
        raise ValueError(f"beam_width must be >= 1, got {beam_width}")

    model.eval()
    src_mask = model.make_src_mask(src)
    memory = model.encode(src, src_mask)

    # Each hypothesis: (tokens_including_bos, cumulative_log_prob, is_done)
    hypotheses: List[Tuple[List[int], float, bool]] = [([bos_id], 0.0, False)]

    def _score(hyp: Tuple[List[int], float, bool]) -> float:
        tokens, log_prob, _ = hyp
        gen_len = max(1, len(tokens) - 1)
        if length_penalty == 0.0:
            return log_prob
        return log_prob / (gen_len ** length_penalty)

    for _ in range(max_new):
        if all(done for _, _, done in hypotheses):
            break

        candidates: List[Tuple[List[int], float, bool]] = []
        active_indices: List[int] = []
        for idx, hyp in enumerate(hypotheses):
            if hyp[2]:
                # Do not expand completed hypotheses.
                candidates.append(hyp)
            else:
                active_indices.append(idx)

        if active_indices:
            ys = torch.tensor(
                [hypotheses[i][0] for i in active_indices],
                dtype=torch.long,
                device=src.device,
            )
            mem_exp = memory.expand(len(active_indices), -1, -1)
            mask_exp = src_mask.expand(len(active_indices), -1, -1, -1)
            logits = model.decode(ys, mem_exp, mask_exp)[:, -1, :]
            log_probs = F.log_softmax(logits, dim=-1)
            topk_lp, topk_ids = torch.topk(
                log_probs, k=min(beam_width, log_probs.size(-1)), dim=-1
            )

            for row, idx in enumerate(active_indices):
                tokens, cum_lp, _ = hypotheses[idx]
                for lp, tok in zip(topk_lp[row].tolist(), topk_ids[row].tolist()):
                    new_tokens = tokens + [tok]
                    new_lp = cum_lp + lp
                    new_done = tok == eos_id
                    candidates.append((new_tokens, new_lp, new_done))

        candidates.sort(key=_score, reverse=True)
        hypotheses = candidates[:beam_width]

    best_tokens = hypotheses[0][0][1:]  # drop BOS
    return torch.tensor([best_tokens], dtype=torch.long, device=src.device)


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
