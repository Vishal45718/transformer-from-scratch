"""Learning-rate scheduler matching Attention Is All You Need (eq. 3)."""
import torch


def noam_scheduler(
    optimizer: torch.optim.Optimizer,
    d_model: int,
    warmup_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Create a LambdaLR implementing d_model^-0.5 * min(step^-0.5, step * warmup^-1.5)."""
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda n: d_model ** -0.5 * min((n + 1) ** -0.5, (n + 1) * warmup_steps ** -1.5),
    )
