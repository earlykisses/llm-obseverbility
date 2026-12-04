"""Uncertainty for eval results: confidence intervals and paired significance tests (pure Python, unit-tested).

Why: dev has 51 answerable questions and test 99, so one question moves accuracy by 1-2 points. Without intervals,
"v1-retrieval 50.0% vs v2-prompt 47.1%" looks like a regression; with them, both are 47-50% +/- 14.

- Binary metrics (0/1 per question: refusals, hallucinations, recall, numeric match) -> Wilson score interval. It
  stays sensible at 0 or 100%: 0 hallucinations in 20 is "0%, 95% CI 0-16%", not "0% +/- 0".
- Answer accuracy gives partial credit (judge 1 / 0.5 / 0) -> percentile bootstrap over questions.
- Two runs on the same questions -> paired: bootstrap CI of the mean difference, plus exact McNemar on the
  questions where exactly one run was fully correct. Pairing removes question difficulty from the comparison.
- Different question sets (dev vs test, or a run without per-item rows) -> unpaired Newcombe interval only.
"""

import math
import random
import statistics

Z95 = 1.959964


def wilson(successes: float, n: int, z: float = Z95) -> tuple[float, float]:
    """95% Wilson score interval for a proportion."""
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def bootstrap_ci(values: list[float], n_boot: int = 10_000, seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean (resampling questions). Seeded: the same file gives the same interval."""
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(n_boot))
    lo = means[int((1 - level) / 2 * n_boot)]
    hi = means[min(n_boot - 1, int((1 + level) / 2 * n_boot))]
    return (lo, hi)


def paired_bootstrap_diff(
    a: list[float], b: list[float], n_boot: int = 10_000, seed: int = 0, level: float = 0.95
) -> tuple[float, float, float]:
    """Mean of (b - a) over the same questions, with a percentile bootstrap CI. Returns (diff, lo, hi)."""
    if len(a) != len(b):
        raise ValueError("paired samples must have the same length")
    diffs = [y - x for x, y in zip(a, b, strict=True)]
    lo, hi = bootstrap_ci(diffs, n_boot=n_boot, seed=seed, level=level)
    return (statistics.mean(diffs) if diffs else 0.0, lo, hi)


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact McNemar p-value. only_a = questions only run A got right, only_b = only run B.
    Questions both runs got right (or both wrong) carry no information about which run is better."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def cohen_kappa(a: list, b: list, weights: str | None = None) -> float:
    """Agreement between two raters beyond chance. weights="linear" for ordered grades (0 < 0.5 < 1): a 0.5-vs-1
    disagreement then costs half as much as 0-vs-1. 1 = perfect, 0 = chance level, < 0 = worse than chance."""
    if len(a) != len(b) or not a:
        raise ValueError("need two equally long, non-empty label lists")
    cats = sorted(set(a) | set(b))
    k, n = len(cats), len(a)
    idx = {c: i for i, c in enumerate(cats)}

    def w(i: int, j: int) -> float:  # disagreement weight
        if weights == "linear" and k > 1:
            return abs(i - j) / (k - 1)
        return 0.0 if i == j else 1.0

    observed = sum(w(idx[x], idx[y]) for x, y in zip(a, b, strict=True)) / n
    pa = [sum(x == c for x in a) / n for c in cats]
    pb = [sum(y == c for y in b) / n for c in cats]
    expected = sum(pa[i] * pb[j] * w(i, j) for i in range(k) for j in range(k))
    return 1.0 if expected == 0 else 1 - observed / expected


def kappa_ci(
    a: list, b: list, weights: str | None = None, n_boot: int = 5_000, seed: int = 0, level: float = 0.95
) -> tuple[float, float]:
    """Percentile bootstrap CI for Cohen's kappa (resampling the rated items). With ~40-80 items it is wide."""
    rng = random.Random(seed)
    pairs = list(zip(a, b, strict=True))
    values = []
    for _ in range(n_boot):
        sample = rng.choices(pairs, k=len(pairs))
        xs, ys = [x for x, _ in sample], [y for _, y in sample]
        if len(set(xs) | set(ys)) > 1:  # a resample with one category has no defined kappa
            values.append(cohen_kappa(xs, ys, weights))
    values.sort()
    if not values:
        return (1.0, 1.0)
    return (
        values[int((1 - level) / 2 * len(values))],
        values[min(len(values) - 1, int((1 + level) / 2 * len(values)))],
    )


def unpaired_diff_ci(p1: float, n1: int, p2: float, n2: int) -> tuple[float, float, float]:
    """Difference p2 - p1 of two independent proportions, Newcombe's hybrid score interval (built from the two
    Wilson intervals). Unlike the plain normal approximation it does not collapse to "+0 to +0" at 0% or 100%.
    Returns (diff, lo, hi)."""
    l1, u1 = wilson(p1 * n1, n1)
    l2, u2 = wilson(p2 * n2, n2)
    d = p2 - p1
    return (d, d - math.sqrt((p2 - l2) ** 2 + (u1 - p1) ** 2), d + math.sqrt((u2 - p2) ** 2 + (p1 - l1) ** 2))
