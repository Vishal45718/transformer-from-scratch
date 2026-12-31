"""Sanity checks for positional encoding, attention, shapes, and masks."""
import math

import torch

from transformer.config import TransformerConfig
from transformer.model import MultiHeadAttention, Transformer, attention, sinusoidal_encoding


def run_checks() -> None:
    """Verify positional encoding, attention scaling, MHA shapes, and masks."""
    torch.manual_seed(0)
    pe = sinusoidal_encoding(4, 8)
    print("Positional encoding (4 positions, D=8):\n", pe.numpy().round(3))

    q, k, v = torch.randn(2, 3, 4), torch.randn(2, 5, 4), torch.randn(2, 5, 6)
    out, w = attention(q, k, v)
    assert out.shape == (2, 3, 6) and w.shape == (2, 3, 5)
    assert torch.allclose(w.sum(-1), torch.ones(2, 3))

    for d_k in (4, 64, 512):
        a, b = torch.randn(20000, d_k), torch.randn(20000, d_k)
        dots = (a * b).sum(-1)
        print(
            f"d_k={d_k:3d}: var(q.k)={dots.var().item():7.1f}  "
            f"after /sqrt(d_k)={(dots / math.sqrt(d_k)).var().item():.2f}"
        )

    x = torch.randn(2, 5, 64)
    mha = MultiHeadAttention(64, 4)
    assert mha(x, x, x).shape == (2, 5, 64) and mha.last_weights.shape == (2, 4, 5, 5)

    # Changing a future target token must not change earlier predictions.
    model = Transformer().eval()
    src = torch.tensor([[1, 2, 3, 4]])
    t1 = torch.tensor([[TransformerConfig.bos_id, 1, 2, 3]])
    t2 = torch.tensor([[TransformerConfig.bos_id, 1, 2, 9]])
    with torch.no_grad():
        o1, o2 = model(src, t1), model(src, t2)
        assert o1.shape == (1, 4, TransformerConfig.vocab_size)
        assert torch.allclose(o1[:, :3], o2[:, :3]), "causal mask leaks the future"
        # Padding the source must not change the result.
        padded = torch.tensor([[1, 2, 3, 4, TransformerConfig.pad_id, TransformerConfig.pad_id]])
        assert torch.allclose(o1, model(padded, t1), atol=1e-5), "padding mask leaks"
    print("All shape and mask checks passed.\n")


if __name__ == "__main__":
    run_checks()
