"""Unit tests for label-smoothed cross-entropy loss."""
import pytest
import torch
import torch.nn as nn

from transformer.training import LabelSmoothingCrossEntropy, build_criterion


class TestLabelSmoothingCrossEntropy:
    @pytest.mark.parametrize("reduction", ["mean", "sum"])
    def test_zero_smoothing_matches_standard_ce(self, reduction: str) -> None:
        torch.manual_seed(0)
        pad_id = 10
        logits = torch.randn(4, 6, 13, requires_grad=True)
        targets = torch.randint(0, 10, (4, 6))
        targets[0, 4:] = pad_id
        targets[2, 5:] = pad_id

        ce = nn.CrossEntropyLoss(ignore_index=pad_id, reduction=reduction)
        ls = LabelSmoothingCrossEntropy(smoothing=0.0, ignore_index=pad_id, reduction=reduction)

        loss_ce = ce(logits.reshape(-1, 13), targets.reshape(-1))
        loss_ls = ls(logits, targets)
        assert torch.allclose(loss_ce, loss_ls, atol=1e-6)

    def test_build_criterion_preserves_standard_ce(self) -> None:
        assert isinstance(build_criterion(pad_id=10, label_smoothing=0.0), nn.CrossEntropyLoss)
        assert isinstance(
            build_criterion(pad_id=10, label_smoothing=0.1), LabelSmoothingCrossEntropy
        )

    def test_pad_tokens_ignored(self) -> None:
        torch.manual_seed(1)
        pad_id = 10
        logits1 = torch.randn(2, 5, 13, requires_grad=True)
        logits2 = logits1.detach().clone()
        targets = torch.tensor([[1, 2, 3, pad_id, pad_id], [4, 5, pad_id, pad_id, pad_id]])
        # Strongly perturb logits at PAD positions
        logits2[targets == pad_id] += 100.0
        logits2.requires_grad_(True)

        crit = LabelSmoothingCrossEntropy(smoothing=0.1, ignore_index=pad_id)
        l1 = crit(logits1, targets)
        l2 = crit(logits2, targets)
        assert torch.allclose(l1, l2, atol=1e-6)

        l1.backward()
        assert torch.allclose(logits1.grad[targets == pad_id], torch.zeros_like(logits1.grad[targets == pad_id]))

    def test_all_pad_batch_is_finite_zero(self) -> None:
        pad_id = 10
        logits = torch.randn(2, 4, 13, requires_grad=True)
        targets = torch.full((2, 4), pad_id, dtype=torch.long)
        crit = LabelSmoothingCrossEntropy(smoothing=0.1, ignore_index=pad_id)
        loss = crit(logits, targets)
        assert torch.isfinite(loss)
        assert loss.item() == 0.0
        loss.backward()
        assert torch.isfinite(logits.grad).all()

    def test_numerical_stability_extreme_logits(self) -> None:
        logits = torch.tensor([[1e4, -1e4, 0.0, 50.0, -50.0]], requires_grad=True)
        targets = torch.tensor([0])
        crit = LabelSmoothingCrossEntropy(smoothing=0.1, ignore_index=4)
        loss = crit(logits, targets)
        assert torch.isfinite(loss)
        loss.backward()
        assert torch.isfinite(logits.grad).all()

    @pytest.mark.parametrize("bad_smoothing", [-0.1, 1.0, 1.5])
    def test_invalid_smoothing_rejected(self, bad_smoothing: float) -> None:
        with pytest.raises(ValueError, match="smoothing"):
            LabelSmoothingCrossEntropy(smoothing=bad_smoothing)
