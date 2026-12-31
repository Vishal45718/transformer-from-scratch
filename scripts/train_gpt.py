"""Train the decoder-only GPT-style Transformer on a small text corpus."""
import argparse
from dataclasses import replace
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from transformer.gpt.config import GPTConfig
from transformer.gpt.data import SMALL_TEXT_CORPUS, CharTokenizer, TextDataset
from transformer.gpt.model import GPTLanguageModel


def compute_lm_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Compute cross-entropy loss for next-token prediction.

    Args:
        logits: Model output of shape (B, T, vocab_size).
        targets: Shifted target token IDs of shape (B, T).
    """
    B, T, V = logits.shape
    return F.cross_entropy(logits.view(B * T, V), targets.view(B * T))


@torch.no_grad()
def evaluate_loss(
    model: GPTLanguageModel,
    loader: DataLoader,
    device: torch.device,
    max_batches: int = 20,
) -> float:
    """Evaluate average cross-entropy loss over up to max_batches."""
    model.eval()
    losses = []
    for i, (x, y) in enumerate(loader):
        if i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        logits = model(x)
        losses.append(compute_lm_loss(logits, y).item())
    model.train()
    return sum(losses) / max(1, len(losses))


def compare_decoding_strategies(
    model: GPTLanguageModel,
    tokenizer: CharTokenizer,
    prompt_text: str,
    device: torch.device,
    max_new_tokens: int = 120,
    seed: int = 42,
) -> Dict[str, str]:
    """Generate and print outputs across greedy, temperature, top-k, and top-p."""
    prompt_ids = torch.tensor([tokenizer.encode(prompt_text)], dtype=torch.long, device=device)
    strategies = [
        ("Greedy (do_sample=False)", dict(do_sample=False)),
        ("Temperature (T=0.5)", dict(do_sample=True, temperature=0.5, seed=seed)),
        ("Temperature (T=1.3)", dict(do_sample=True, temperature=1.3, seed=seed)),
        ("Top-k (T=0.8, k=5)", dict(do_sample=True, temperature=0.8, top_k=5, seed=seed)),
        ("Top-p (T=0.8, p=0.9)", dict(do_sample=True, temperature=0.8, top_p=0.9, seed=seed)),
    ]

    outputs: Dict[str, str] = {}
    print("\n=== Decoding Strategy Comparison ===")
    for label, kwargs in strategies:
        out_ids = model.generate(prompt_ids, max_new_tokens=max_new_tokens, **kwargs)
        decoded = tokenizer.decode(out_ids[0].tolist())
        outputs[label] = decoded
        print(f"\n[{label}]\n{decoded}")
    print("\n====================================")
    return outputs


def train_gpt(
    text: str = SMALL_TEXT_CORPUS,
    config: Optional[GPTConfig] = None,
    device_str: Optional[str] = None,
    max_new_tokens: int = 120,
) -> Dict[str, object]:
    """Train GPTLanguageModel on text and return model, tokenizer, and metrics."""
    base_cfg = config or GPTConfig()
    torch.manual_seed(base_cfg.seed)

    device = torch.device(
        device_str if device_str else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    tokenizer = CharTokenizer(text)
    cfg = replace(base_cfg, vocab_size=tokenizer.vocab_size)
    token_ids = tokenizer.encode(text)

    split_idx = int(0.9 * len(token_ids))
    train_ds = TextDataset(token_ids[:split_idx], cfg.block_size)
    val_ds = TextDataset(token_ids[split_idx:], cfg.block_size)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)

    model = GPTLanguageModel(cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Training GPT on {device} | vocab_size={cfg.vocab_size} | params={n_params:,}")

    model.train()
    step = 0
    history = []
    train_iter = iter(train_loader)

    while step < cfg.max_steps:
        try:
            x, y = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            x, y = next(train_iter)

        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = compute_lm_loss(logits, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()

        step += 1
        if step == 1 or step % cfg.eval_interval == 0 or step == cfg.max_steps:
            val_loss = evaluate_loss(model, val_loader, device)
            history.append((step, loss.item(), val_loss))
            print(
                f"step {step:4d}/{cfg.max_steps} | "
                f"train_loss={loss.item():.4f} | val_loss={val_loss:.4f}"
            )

    # Compare autoregressive decoding strategies
    prompt_text = text[:16]
    samples = compare_decoding_strategies(
        model,
        tokenizer,
        prompt_text=prompt_text,
        device=device,
        max_new_tokens=max_new_tokens,
        seed=cfg.seed,
    )

    return {
        "model": model,
        "tokenizer": tokenizer,
        "config": cfg,
        "history": history,
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train decoder-only GPT on a text corpus.")
    parser.add_argument("--text-file", type=Path, default=None, help="Optional path to .txt corpus")
    parser.add_argument("--max-steps", type=int, default=300, help="Number of training steps")
    parser.add_argument("--max-new-tokens", type=int, default=120, help="Tokens to generate")
    args = parser.parse_args()

    text = args.text_file.read_text(encoding="utf-8") if args.text_file else SMALL_TEXT_CORPUS
    cfg = GPTConfig(max_steps=args.max_steps)
    train_gpt(text=text, config=cfg, max_new_tokens=args.max_new_tokens)


if __name__ == "__main__":
    main()
