"""English-to-French translation training and evaluation using the Transformer model."""
import argparse
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from transformer.config import TransformerConfig
from transformer.data import (
    BOS_ID,
    EOS_ID,
    PAD_ID,
    TranslationDataset,
    Vocabulary,
    load_tsv_pairs,
    split_translation_pairs,
    tokenize,
    translation_collate,
)
from transformer.inference import beam_search_decode, greedy_decode, trim
from transformer.model import Transformer
from transformer.training import (
    MetricsLogger,
    build_criterion,
    compute_bleu,
    noam_scheduler,
    plot_metrics,
    resume_training,
    save_best_checkpoint,
    save_checkpoint,
)


@torch.no_grad()
def translate_sentence(
    model: Transformer,
    sentence: str,
    src_vocab: Vocabulary,
    tgt_vocab: Vocabulary,
    max_len: int = 32,
    device: torch.device = torch.device("cpu"),
    beam_width: int = 1,
) -> List[str]:
    """Autoregressively translate a single English sentence into French tokens."""
    model.eval()
    src_ids = src_vocab.encode(tokenize(sentence), add_eos=True, max_len=max_len)
    src = torch.tensor([src_ids], dtype=torch.long, device=device)

    if beam_width > 1:
        pred_ids = beam_search_decode(
            model,
            src,
            beam_width=beam_width,
            max_new=max_len,
            bos_id=tgt_vocab.bos_id,
            eos_id=tgt_vocab.eos_id,
            pad_id=tgt_vocab.pad_id,
        )[0].tolist()
    else:
        pred_ids = greedy_decode(
            model,
            src,
            max_new=max_len,
            bos_id=tgt_vocab.bos_id,
            eos_id=tgt_vocab.eos_id,
            pad_id=tgt_vocab.pad_id,
        )[0].tolist()

    trimmed = trim(pred_ids, eos_id=tgt_vocab.eos_id, pad_id=tgt_vocab.pad_id)
    return tgt_vocab.decode(trimmed, skip_special=True)


@torch.no_grad()
def evaluate_translation(
    model: Transformer,
    pairs: Sequence[Tuple[str, str]],
    src_vocab: Vocabulary,
    tgt_vocab: Vocabulary,
    max_len: int = 32,
    batch_size: int = 32,
    device: torch.device = torch.device("cpu"),
    beam_width: int = 1,
) -> Dict[str, Optional[float]]:
    """Compute validation loss, token accuracy, exact-match accuracy, and BLEU."""
    if not pairs:
        return {"val_loss": None, "token_acc": None, "exact_match_acc": None, "bleu": None}

    model.eval()
    criterion = nn.CrossEntropyLoss(ignore_index=tgt_vocab.pad_id, reduction="sum")
    ds = TranslationDataset(pairs, src_vocab, tgt_vocab, max_len=max_len)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda b: translation_collate(b, pad_id=tgt_vocab.pad_id),
    )

    total_loss = 0.0
    correct_tokens = 0
    total_tokens = 0

    for src, tgt_in, tgt_out in loader:
        src, tgt_in, tgt_out = src.to(device), tgt_in.to(device), tgt_out.to(device)
        logits = model(src, tgt_in)
        total_loss += criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1)).item()
        preds = logits.argmax(dim=-1)
        mask = tgt_out != tgt_vocab.pad_id
        correct_tokens += (preds[mask] == tgt_out[mask]).sum().item()
        total_tokens += mask.sum().item()

    refs: List[List[str]] = []
    hyps: List[List[str]] = []
    exact = 0
    for en, fr in pairs:
        ref_toks = tokenize(fr)[: max_len - 1]
        hyp_toks = translate_sentence(
            model, en, src_vocab, tgt_vocab, max_len=max_len, device=device, beam_width=beam_width
        )
        refs.append(ref_toks)
        hyps.append(hyp_toks)
        if hyp_toks == ref_toks:
            exact += 1

    return {
        "val_loss": total_loss / total_tokens if total_tokens > 0 else None,
        "token_acc": correct_tokens / total_tokens if total_tokens > 0 else None,
        "exact_match_acc": exact / len(pairs),
        "bleu": compute_bleu(refs, hyps, max_n=4, smooth=True),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Transformer on English-to-French translation.")
    parser.add_argument("--data", type=str, default="src/transformer/data/en_fr_sample.tsv", help="TSV dataset path.")
    parser.add_argument("--max-pairs", type=int, default=None, help="Limit number of sentence pairs.")
    parser.add_argument("--max-len", type=int, default=32, help="Maximum sequence length.")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size.")
    parser.add_argument("--epochs", type=int, default=20, help="Number of epochs.")
    parser.add_argument("--d-model", type=int, default=64, help="Model embedding dimension.")
    parser.add_argument("--n-heads", type=int, default=4, help="Number of attention heads.")
    parser.add_argument("--d-ff", type=int, default=128, help="Feed-forward dimension.")
    parser.add_argument("--n-layers", type=int, default=2, help="Encoder/decoder layers.")
    parser.add_argument("--dropout", type=float, default=0.1, help="Dropout rate.")
    parser.add_argument("--warmup-steps", type=int, default=100, help="Noam warmup steps.")
    parser.add_argument("--label-smoothing", type=float, default=0.0, help="Label smoothing factor.")
    parser.add_argument("--min-freq", type=int, default=1, help="Minimum token frequency for vocab.")
    parser.add_argument("--beam-width", type=int, default=1, help="Beam width for inference/eval.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--device", type=str, default=None, help="Device: cpu or cuda.")
    parser.add_argument("--log-dir", type=str, default="experiments/translation/logs", help="Logs/plots dir.")
    parser.add_argument(
        "--checkpoint-dir", type=str, default="experiments/translation/checkpoints", help="Checkpoint dir."
    )
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume.")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    pairs = load_tsv_pairs(args.data, max_pairs=args.max_pairs)
    train_pairs, val_pairs, test_pairs = split_translation_pairs(
        pairs, train_ratio=0.8, val_ratio=0.1, seed=args.seed
    )

    log_path = Path(args.log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    src_vocab_path = log_path / "src_vocab.json"
    tgt_vocab_path = log_path / "tgt_vocab.json"

    if args.resume and src_vocab_path.exists() and tgt_vocab_path.exists():
        src_vocab = Vocabulary.load(src_vocab_path)
        tgt_vocab = Vocabulary.load(tgt_vocab_path)
    else:
        src_vocab = Vocabulary.build([tokenize(en) for en, _ in train_pairs], min_freq=args.min_freq)
        tgt_vocab = Vocabulary.build([tokenize(fr) for _, fr in train_pairs], min_freq=args.min_freq)
        src_vocab.save(src_vocab_path)
        tgt_vocab.save(tgt_vocab_path)

    train_ds = TranslationDataset(train_pairs, src_vocab, tgt_vocab, max_len=args.max_len)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda b: translation_collate(b, pad_id=PAD_ID),
    )

    model = Transformer(
        src_vocab=len(src_vocab),
        tgt_vocab=len(tgt_vocab),
        d_model=args.d_model,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        n_layers=args.n_layers,
        dropout=args.dropout,
        pad_id=PAD_ID,
        max_pe_len=max(args.max_len, 64),
    ).to(device)

    cfg = TransformerConfig(
        pad_id=PAD_ID,
        bos_id=BOS_ID,
        eos_id=EOS_ID,
        vocab_size=len(tgt_vocab),
        max_len=args.max_len,
        max_pe_len=max(args.max_len, 64),
        d_model=args.d_model,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        n_layers=args.n_layers,
        dropout=args.dropout,
        batch_size=args.batch_size,
        epochs=args.epochs,
        warmup_steps=args.warmup_steps,
        label_smoothing=args.label_smoothing,
        data_seed=args.seed,
        train_seed=args.seed,
    )

    criterion = build_criterion(pad_id=PAD_ID, label_smoothing=args.label_smoothing)
    opt = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
    sched = noam_scheduler(opt, args.d_model, args.warmup_steps)
    logger = MetricsLogger(log_dir=args.log_dir)

    start_epoch = 1
    step = 0
    best_acc = -1.0
    if args.resume:
        start_epoch, step, best_acc = resume_training(
            args.resume, model=model, optimizer=opt, scheduler=sched, device=device
        )
        print(f"Resumed from {args.resume} at epoch {start_epoch}, step {step}")

    print(
        f"Dataset: {len(pairs)} pairs (train={len(train_pairs)}, val={len(val_pairs)}, "
        f"test={len(test_pairs)}) | src_vocab={len(src_vocab)}, tgt_vocab={len(tgt_vocab)} | "
        f"params={sum(p.numel() for p in model.parameters()):,} | device={device}"
    )

    total_t0 = time.perf_counter()
    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        loss_sum = 0.0
        grad_norm_sum = 0.0
        n_batches = 0
        last_lr = opt.param_groups[0]["lr"]

        for src, tgt_in, tgt_out in train_loader:
            src, tgt_in, tgt_out = src.to(device), tgt_in.to(device), tgt_out.to(device)
            logits = model(src, tgt_in)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
            opt.zero_grad()
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item()
            opt.step()
            sched.step()
            step += 1

            last_lr = opt.param_groups[0]["lr"]
            loss_sum += loss.item()
            grad_norm_sum += grad_norm
            n_batches += 1

            logger.log_step(
                step=step,
                epoch=epoch,
                train_loss=loss.item(),
                lr=last_lr,
                grad_norm=grad_norm,
            )

        epoch_time = time.perf_counter() - t0
        avg_train_loss = loss_sum / n_batches if n_batches > 0 else 0.0
        avg_grad_norm = grad_norm_sum / n_batches if n_batches > 0 else 0.0

        val_metrics = evaluate_translation(
            model,
            val_pairs,
            src_vocab,
            tgt_vocab,
            max_len=args.max_len,
            batch_size=args.batch_size,
            device=device,
            beam_width=args.beam_width,
        )
        logger.log_epoch(
            epoch=epoch,
            train_loss=avg_train_loss,
            val_loss=val_metrics["val_loss"],
            exact_match_acc=val_metrics["exact_match_acc"],
            token_acc=val_metrics["token_acc"],
            epoch_time_sec=epoch_time,
            lr=last_lr,
            grad_norm=avg_grad_norm,
        )

        save_checkpoint(
            Path(args.checkpoint_dir) / "last.pt",
            model=model,
            optimizer=opt,
            scheduler=sched,
            epoch=epoch,
            step=step,
            loss=avg_train_loss,
            val_acc=val_metrics["exact_match_acc"] if val_metrics["exact_match_acc"] is not None else -1.0,
            cfg=cfg,
        )
        if val_metrics["exact_match_acc"] is not None:
            best_acc, _ = save_best_checkpoint(
                args.checkpoint_dir,
                model=model,
                optimizer=opt,
                scheduler=sched,
                epoch=epoch,
                step=step,
                loss=avg_train_loss,
                val_acc=val_metrics["exact_match_acc"],
                best_acc=best_acc,
                cfg=cfg,
            )

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            val_str = (
                f"val_loss {val_metrics['val_loss']:.4f}  tok_acc {val_metrics['token_acc']:.1%}  "
                f"exact {val_metrics['exact_match_acc']:.1%}  bleu {val_metrics['bleu']:.3f}"
                if val_metrics["val_loss"] is not None
                else "(no val)"
            )
            print(f"epoch {epoch:3d} ({epoch_time:.2f}s) | train_loss {avg_train_loss:.4f} | {val_str}")

    total_time = time.perf_counter() - total_t0
    print(f"\nTotal training time: {total_time:.2f}s")
    plot_metrics(log_dir=args.log_dir)

    test_metrics = evaluate_translation(
        model,
        test_pairs,
        src_vocab,
        tgt_vocab,
        max_len=args.max_len,
        batch_size=args.batch_size,
        device=device,
        beam_width=args.beam_width,
    )
    print(
        f"Test set ({len(test_pairs)} pairs) | loss {test_metrics['val_loss']:.4f} | "
        f"token_acc {test_metrics['token_acc']:.1%} | exact_match {test_metrics['exact_match_acc']:.1%} | "
        f"BLEU {test_metrics['bleu']:.3f}"
    )

    print("\nSample translations (train/val/test):")
    examples = (test_pairs + val_pairs + train_pairs[:3])[:5]
    for en, fr in examples:
        pred = " ".join(
            translate_sentence(
                model,
                en,
                src_vocab,
                tgt_vocab,
                max_len=args.max_len,
                device=device,
                beam_width=args.beam_width,
            )
        )
        print(f"  EN:  {en}")
        print(f"  REF: {fr}")
        print(f"  GEN: {pred}\n")


if __name__ == "__main__":
    main()
