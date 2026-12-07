"""95%-интервалы: Уилсон для долей, percentile bootstrap для среднего."""

from statistics import NormalDist

import numpy as np


def wilson(successes: int, total: int, confidence: float = 0.95) -> tuple[float, float]:
    if total < 1 or not 0 <= successes <= total or not 0 < confidence < 1:
        raise ValueError("wilson: нужны 0 <= successes <= total, total > 0, confidence в (0, 1)")
    z = NormalDist().inv_cdf((1 + confidence) / 2)
    p = successes / total
    den = 1 + z * z / total
    center = (p + z * z / (2 * total)) / den
    radius = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / den
    return max(0.0, center - radius), min(1.0, center + radius)


def bootstrap_mean(
    values, rng: np.random.Generator, samples: int = 2000, confidence: float = 0.95
) -> tuple[float, float] | None:
    values = np.asarray(values, float)
    if samples < 1 or not 0 < confidence < 1:
        raise ValueError("bootstrap: samples > 0, confidence в (0, 1)")
    if len(values) == 0:
        return None
    # Память ограничена даже для десятков тысяч эпизодов.
    means = np.empty(samples)
    for i in range(0, samples, 128):
        count = min(128, samples - i)
        means[i : i + count] = rng.choice(values, (count, len(values))).mean(axis=1)
    alpha = (1 - confidence) / 2
    lo, hi = np.quantile(means, [alpha, 1 - alpha])
    return float(lo), float(hi)
