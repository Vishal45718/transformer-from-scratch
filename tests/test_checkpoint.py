"""Tests for model checkpointing, identical predictions, and training resumption."""
import tempfile
from pathlib import Path

import torch
import torch.nn as nn

from transformer.config import TransformerConfig
from transformer.data import collate
from transformer.inference import greedy_decode
from transformer.model import Transformer
from transformer.training import (
    load_checkpoint,
    noam_scheduler,
    resume_training,
    save_best_checkpoint,
    save_checkpoint,
)


def test_checkpoint_save_load_and_resume() -> None:
    """Verify save/load preserves predictions and resume advances epoch/step."""
    torch.manual_seed(0)
    cfg = TransformerConfig()
    model = Transformer(
        vocab=cfg.vocab_size,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        d_ff=cfg.d_ff,
        n_layers=cfg.n_layers,
        dropout=cfg.dropout,
        pad_id=cfg.pad_id,
        max_pe_len=cfg.max_pe_len,
    )
    opt = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
    sched = noam_scheduler(opt, cfg.d_model, cfg.warmup_steps)
    criterion = nn.CrossEntropyLoss(ignore_index=cfg.pad_id)

    # Run a few synthetic training steps
    src, tgt_in, tgt_out = collate([(3, 7, 2, 9, 4), (1, 5, 8)])
    for _ in range(3):
        logits = model(src, tgt_in)
        loss = criterion(logits.reshape(-1, cfg.vocab_size), tgt_out.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        preds_before = greedy_decode(model, src)

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = Path(tmpdir) / "last.pt"
        save_checkpoint(
            ckpt_path,
            model=model,
            optimizer=opt,
            scheduler=sched,
            epoch=2,
            step=3,
            loss=loss.item(),
            val_acc=0.75,
            cfg=cfg,
        )

        # Fresh model & optimizer
        fresh_model = Transformer(
            vocab=cfg.vocab_size,
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            d_ff=cfg.d_ff,
            n_layers=cfg.n_layers,
            dropout=cfg.dropout,
            pad_id=cfg.pad_id,
            max_pe_len=cfg.max_pe_len,
        )
        fresh_opt = torch.optim.Adam(fresh_model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
        fresh_sched = noam_scheduler(fresh_opt, cfg.d_model, cfg.warmup_steps)

        load_checkpoint(ckpt_path, fresh_model, fresh_opt, fresh_sched, device="cpu")
        fresh_model.eval()
        with torch.no_grad():
            preds_after = greedy_decode(fresh_model, src)
        assert torch.equal(preds_before, preds_after), "Predictions differ after loading checkpoint"

        # Best checkpoint saving
        best_acc, saved = save_best_checkpoint(
            tmpdir, fresh_model, fresh_opt, fresh_sched, 2, 3, loss.item(), 0.75, 0.50, cfg
        )
        assert saved and best_acc == 0.75 and (Path(tmpdir) / "best.pt").exists()

        # Resume training
        start_epoch, global_step, resumed_best = resume_training(
            ckpt_path, fresh_model, fresh_opt, fresh_sched, device="cpu"
        )
        assert start_epoch == 3 and global_step == 3 and resumed_best == 0.75

        fresh_model.train()
        logits = fresh_model(src, tgt_in)
        next_loss = criterion(logits.reshape(-1, cfg.vocab_size), tgt_out.reshape(-1))
        fresh_opt.zero_grad()
        next_loss.backward()
        fresh_opt.step()
        fresh_sched.step()

    print("All checkpoint save, load, and resume checks passed.")


if __name__ == "__main__":
    test_checkpoint_save_load_and_resume()
