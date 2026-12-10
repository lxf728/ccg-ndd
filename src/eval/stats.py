from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Any, Callable, Iterable, Sequence


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> dict[str, float]:
    if total <= 0:
        return {"estimate": 0.0, "low": 0.0, "high": 0.0}
    p = successes / total
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denom
    return {"estimate": p, "low": max(0.0, center - half), "high": min(1.0, center + half)}


def _average_ranks(values: Sequence[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    idx = 0
    while idx < len(indexed):
        end = idx + 1
        while end < len(indexed) and indexed[end][1] == indexed[idx][1]:
            end += 1
        rank = (idx + 1 + end) / 2
        for original_idx, _ in indexed[idx:end]:
            ranks[original_idx] = rank
        idx = end
    return ranks


def auc(scores: Sequence[float], labels: Sequence[int]) -> float:
    if len(scores) != len(labels) or not scores:
        return 0.0
    positives = sum(1 for label in labels if label)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return 0.5
    ranks = _average_ranks(scores)
    pos_rank_sum = sum(rank for rank, label in zip(ranks, labels) if label)
    return (pos_rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def spearman(scores: Sequence[float], labels: Sequence[int]) -> float:
    if len(scores) != len(labels) or len(scores) < 2:
        return 0.0
    x = _average_ranks(scores)
    y = _average_ranks([float(label) for label in labels])
    mean_x = sum(x) / len(x)
    mean_y = sum(y) / len(y)
    num = sum((a - mean_x) * (b - mean_y) for a, b in zip(x, y))
    den_x = math.sqrt(sum((a - mean_x) ** 2 for a in x))
    den_y = math.sqrt(sum((b - mean_y) ** 2 for b in y))
    if not den_x or not den_y:
        return 0.0
    return num / (den_x * den_y)


def percentile_interval(values: Sequence[float], alpha: float = 0.05) -> dict[str, float]:
    if not values:
        return {"low": 0.0, "high": 0.0}
    ordered = sorted(values)
    low_idx = max(0, min(len(ordered) - 1, int(math.floor((alpha / 2) * (len(ordered) - 1)))))
    high_idx = max(0, min(len(ordered) - 1, int(math.ceil((1 - alpha / 2) * (len(ordered) - 1)))))
    return {"low": ordered[low_idx], "high": ordered[high_idx]}


def cluster_bootstrap(
    rows: Sequence[Any],
    cluster_fn: Callable[[Any], str],
    metric_fn: Callable[[list[Any]], float],
    b: int = 1000,
    seed: int = 13,
) -> dict[str, float]:
    if not rows:
        return {"estimate": 0.0, "low": 0.0, "high": 0.0}
    clusters: dict[str, list[Any]] = defaultdict(list)
    for row in rows:
        clusters[cluster_fn(row)].append(row)
    keys = sorted(clusters)
    estimate = metric_fn(list(rows))
    rng = random.Random(seed)
    samples = []
    for _ in range(b):
        selected: list[Any] = []
        for key in (rng.choice(keys) for _ in keys):
            selected.extend(clusters[key])
        samples.append(metric_fn(selected))
    interval = percentile_interval(samples)
    return {"estimate": estimate, **interval}


def bootstrap_curve(
    rows: Sequence[Any],
    cluster_fn: Callable[[Any], str],
    curve_fn: Callable[[list[Any]], dict[str, float]],
    b: int = 1000,
    seed: int = 13,
) -> dict[str, dict[str, float]]:
    estimate = curve_fn(list(rows))
    if not rows:
        return {key: {"estimate": value, "low": 0.0, "high": 0.0} for key, value in estimate.items()}
    clusters: dict[str, list[Any]] = defaultdict(list)
    for row in rows:
        clusters[cluster_fn(row)].append(row)
    keys = sorted(clusters)
    rng = random.Random(seed)
    samples: dict[str, list[float]] = {key: [] for key in estimate}
    for _ in range(b):
        selected: list[Any] = []
        for key in (rng.choice(keys) for _ in keys):
            selected.extend(clusters[key])
        curve = curve_fn(selected)
        for key in estimate:
            samples[key].append(curve.get(key, 0.0))
    return {
        key: {"estimate": value, **percentile_interval(samples[key])}
        for key, value in estimate.items()
    }
