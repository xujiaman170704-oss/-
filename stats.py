"""Small dependency-free statistical helpers for the report."""

from __future__ import annotations

import math
import random
from typing import Iterable


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else float("nan")


def sd(values: Iterable[float]) -> float:
    values = list(values)
    if len(values) < 2:
        return 0.0
    m = mean(values)
    return math.sqrt(sum((x - m) ** 2 for x in values) / (len(values) - 1))


def bootstrap_ci(values: list[float], seed: int = 0, rounds: int = 5000) -> tuple[float, float]:
    if not values:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    samples = []
    for _ in range(rounds):
        samples.append(mean([values[rng.randrange(len(values))] for _ in values]))
    samples.sort()
    return samples[int(0.025 * rounds)], samples[int(0.975 * rounds) - 1]


def summarize(values: list[float]) -> dict[str, float]:
    lo, hi = bootstrap_ci(values)
    return {"n": len(values), "mean": mean(values), "sd": sd(values), "ci95_low": lo, "ci95_high": hi}
