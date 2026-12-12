"""Statistics for comparing two models on the same examples.

Everything here is a pure function of numbers: no I/O, and randomness only
through a seeded random.Random. The unit of evidence is the example. When a
run has repeats, each model's correctness is first averaged per example, so
resampling examples carries the run-to-run variance into every interval.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import NormalDist

_NORMAL = NormalDist()


def quantile(ordered: Sequence[float], q: float) -> float:
    """Linear-interpolation quantile of an already sorted, non-empty sequence."""
    if not ordered:
        raise ValueError("quantile of an empty sequence")
    pos = q * (len(ordered) - 1)
    low = math.floor(pos)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def wilson(correct: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for one accuracy. Behaves sensibly at 0 and n."""
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= correct <= n:
        raise ValueError("correct must be between 0 and n")
    z = _NORMAL.inv_cdf(0.5 + confidence / 2)
    p = correct / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    # At 0 or n correct the bound is exactly 0 or 1; floating point can miss by 1e-17.
    lower = 0.0 if correct == 0 else max(0.0, centre - half)
    upper = 1.0 if correct == n else min(1.0, centre + half)
    return lower, upper


@dataclass(frozen=True)
class PairedBootstrap:
    """Bootstrap distribution of mean(candidate - reference) over examples."""

    n: int
    diff: float  # observed mean difference
    diffs: tuple[float, ...]  # sorted bootstrap means

    def lower(self, confidence: float = 0.95) -> float:
        """One-sided lower bound at this confidence."""
        return quantile(self.diffs, 1 - confidence)

    def upper(self, confidence: float = 0.95) -> float:
        """One-sided upper bound at this confidence."""
        return quantile(self.diffs, confidence)

    def p_not_noninferior(self, delta: float) -> float:
        """Bootstrap p-value for H0: true difference <= -delta.

        The share of resampled differences at or below -delta, with the usual
        +1 correction so the p-value is never exactly zero.
        """
        at_or_below = sum(1 for d in self.diffs if d <= -delta)
        return (at_or_below + 1) / (len(self.diffs) + 1)

    def p_not_worse_than_margin(self, delta: float) -> float:
        """Bootstrap p-value for H0: true difference >= -delta (used to call 'clearly worse')."""
        at_or_above = sum(1 for d in self.diffs if d >= -delta)
        return (at_or_above + 1) / (len(self.diffs) + 1)


def paired_bootstrap(
    reference: Sequence[float],
    candidate: Sequence[float],
    *,
    iterations: int = 10_000,
    seed: int = 0,
) -> PairedBootstrap:
    """Resample examples with replacement, keeping each example's pair together.

    reference[i] and candidate[i] are the two models' mean correctness (0..1)
    on example i, averaged over repeats.
    """
    if len(reference) != len(candidate):
        raise ValueError("reference and candidate must cover the same examples")
    n = len(reference)
    if n == 0:
        raise ValueError("no examples to compare")
    if iterations < 1:
        raise ValueError("iterations must be at least 1")
    d = [c - r for r, c in zip(reference, candidate, strict=True)]
    rng = random.Random(seed)
    means = []
    for _ in range(iterations):
        total = 0.0
        for _ in range(n):
            total += d[rng.randrange(n)]
        means.append(total / n)
    means.sort()
    return PairedBootstrap(n=n, diff=sum(d) / n, diffs=tuple(means))


def bootstrap_mean(
    values: Sequence[float], *, iterations: int = 10_000, seed: int = 0
) -> PairedBootstrap:
    """Bootstrap distribution of a single mean (the 'difference' from zero)."""
    return paired_bootstrap([0.0] * len(values), values, iterations=iterations, seed=seed)


@dataclass(frozen=True)
class McNemar:
    reference_only: int  # examples only the reference got right
    candidate_only: int  # examples only the candidate got right
    p_value: float  # exact two-sided


def mcnemar(reference: Sequence[bool], candidate: Sequence[bool]) -> McNemar:
    """Exact McNemar test on one correct/incorrect outcome per example.

    Only discordant examples carry information. Under H0 (equal accuracy)
    each discordant example is equally likely to favour either model, so the
    count is Binomial(n_discordant, 1/2).
    """
    if len(reference) != len(candidate):
        raise ValueError("reference and candidate must cover the same examples")
    ref_only = sum(1 for r, c in zip(reference, candidate, strict=True) if r and not c)
    cand_only = sum(1 for r, c in zip(reference, candidate, strict=True) if c and not r)
    return McNemar(ref_only, cand_only, exact_binomial_two_sided(ref_only, ref_only + cand_only))


def exact_binomial_two_sided(k: int, n: int) -> float:
    """Two-sided exact p-value for k successes in n trials at p = 1/2."""
    if n == 0:
        return 1.0
    tail = min(k, n - k)
    prob: float = sum(math.comb(n, i) for i in range(tail + 1)) / 2**n
    return min(1.0, 2 * prob)


def holm(p_values: Mapping[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values. Reject where adjusted p < alpha.

    Controls the chance of any false 'pass' across the whole family of
    candidates at alpha, without assuming the tests are independent.
    """
    ordered = sorted(p_values.items(), key=lambda kv: (kv[1], kv[0]))
    m = len(ordered)
    adjusted: dict[str, float] = {}
    running = 0.0
    for i, (name, p) in enumerate(ordered):
        running = max(running, min(1.0, (m - i) * p))
        adjusted[name] = running
    return adjusted


def sample_size_noninferiority(
    variance: float,
    delta: float,
    *,
    true_diff: float = 0.0,
    alpha: float = 0.05,
    power: float = 0.8,
) -> int:
    """Examples needed to show non-inferiority at margin delta.

    variance is the per-example variance of (candidate - reference), taken
    from a pilot run. true_diff is the difference you expect (0 means "equally
    good"). One-sided test: n = (z_(1-alpha) + z_power)^2 * variance / (delta + true_diff)^2.
    """
    if delta <= 0:
        raise ValueError("delta must be positive")
    gap = delta + true_diff
    if gap <= 0:
        raise ValueError("a true difference at or beyond -delta can never pass")
    if variance < 0:
        raise ValueError("variance cannot be negative")
    z = _NORMAL.inv_cdf(1 - alpha) + _NORMAL.inv_cdf(power)
    return max(1, math.ceil(z * z * variance / (gap * gap)))


def discordance_variance(reference_only: float, candidate_only: float) -> float:
    """Variance of a per-example difference from the two discordance rates.

    With single 0/1 outcomes, d is +1 with rate candidate_only, -1 with rate
    reference_only, 0 otherwise.
    """
    return reference_only + candidate_only - (candidate_only - reference_only) ** 2


def variance(values: Sequence[float]) -> float:
    """Sample variance (n - 1). Zero for fewer than two values."""
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    return sum((v - mean) ** 2 for v in values) / (n - 1)
