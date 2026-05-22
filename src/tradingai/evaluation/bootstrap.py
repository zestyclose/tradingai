"""Bootstrap confidence interval for Sharpe ratio."""
import random
from decimal import Decimal
from typing import Sequence


_MINUTES_PER_YEAR = Decimal("525600")
_ZERO = Decimal("0")


def bootstrap_sharpe_ci(
    bar_returns: Sequence[Decimal],
    n_resamples: int = 5000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[Decimal, Decimal]:
    """
    Resample bar_returns with replacement n_resamples times.
    Each sample computes annualized Sharpe = mean/std * sqrt(525600).
    Returns (lower, upper) percentile bounds at the given confidence level.
    """
    n = len(bar_returns)
    if n < 2:
        return (_ZERO, _ZERO)

    rng = random.Random(seed)
    returns_list = list(bar_returns)
    sharpes: list[Decimal] = []

    for _ in range(n_resamples):
        sample = [returns_list[rng.randrange(n)] for _ in range(n)]
        mean = sum(sample, _ZERO) / Decimal(n)
        var = sum((r - mean) ** 2 for r in sample) / Decimal(n)
        if var <= _ZERO:
            sharpes.append(_ZERO)
        else:
            sharpes.append((mean / var.sqrt()) * _MINUTES_PER_YEAR.sqrt())

    sharpes.sort()
    alpha = (1.0 - confidence) / 2.0
    lo_idx = int(alpha * n_resamples)
    hi_idx = int((1.0 - alpha) * n_resamples) - 1
    return (sharpes[lo_idx], sharpes[hi_idx])
