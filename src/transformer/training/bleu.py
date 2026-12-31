"""Dependency-free corpus BLEU score calculation with smoothing."""
from collections import Counter
import math
from typing import Sequence, Tuple


def _ngrams(tokens: Sequence[str], n: int) -> Counter[Tuple[str, ...]]:
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def compute_bleu(
    references: Sequence[Sequence[str]],
    hypotheses: Sequence[Sequence[str]],
    max_n: int = 4,
    smooth: bool = True,
) -> float:
    """Compute corpus BLEU score in [0.0, 1.0].

    Uses add-1 smoothing for clipped n-gram precisions when ``smooth=True``
    so short sentences or zero higher-order matches remain well-defined.
    """
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses must have the same length")
    if not references:
        return 0.0

    clipped_counts = [0] * max_n
    total_counts = [0] * max_n
    ref_len = 0
    hyp_len = 0

    for ref, hyp in zip(references, hypotheses):
        ref_len += len(ref)
        hyp_len += len(hyp)
        for n in range(1, max_n + 1):
            ref_ng = _ngrams(ref, n)
            hyp_ng = _ngrams(hyp, n)
            total_counts[n - 1] += sum(hyp_ng.values())
            for ng, count in hyp_ng.items():
                clipped_counts[n - 1] += min(count, ref_ng.get(ng, 0))

    if hyp_len == 0:
        return 0.0

    precisions = []
    for c, t in zip(clipped_counts, total_counts):
        if smooth:
            precisions.append((c + 1.0) / (t + 1.0))
        else:
            if t == 0 or c == 0:
                return 0.0
            precisions.append(c / t)

    bp = 1.0 if hyp_len > ref_len else math.exp(1.0 - (ref_len / hyp_len))
    geo_mean = math.exp(sum(math.log(p) for p in precisions) / max_n)
    return bp * geo_mean
