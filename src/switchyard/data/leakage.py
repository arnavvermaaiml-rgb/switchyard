"""Find exact and near-duplicate examples across the dev and test splits.

Similarity is Jaccard over character 5-grams of normalized text. To avoid
comparing every pair, candidates are found with prefix filtering: order all
shingles from rarest to most common; two sets with Jaccard >= t must share at
least one shingle among the first |A| - ceil(t * |A|) + 1 of each. Candidates
are then checked exactly, so no pair above the threshold is missed.
"""

from __future__ import annotations

import math
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from switchyard.data.schema import Example

SHINGLE = 5


def normalize(text: str) -> str:
    """Unicode-fold, lowercase, drop punctuation and symbols, collapse whitespace."""
    folded = unicodedata.normalize("NFKC", text).casefold()
    kept = "".join(" " if unicodedata.category(ch)[0] in "PSZC" else ch for ch in folded)
    return " ".join(kept.split())


def shingles(text: str, n: int = SHINGLE) -> frozenset[str]:
    norm = normalize(text)
    if len(norm) <= n:
        return frozenset([norm])
    return frozenset(norm[i : i + n] for i in range(len(norm) - n + 1))


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


@dataclass(frozen=True)
class Leak:
    dev_id: str
    test_id: str
    similarity: float
    kind: Literal["exact", "near"]


def _prefix(ordered: list[str], threshold: float) -> list[str]:
    size = len(ordered)
    return ordered[: size - math.ceil(threshold * size) + 1]


def find_leaks(
    dev: Sequence[Example], test: Sequence[Example], threshold: float = 0.8
) -> list[Leak]:
    """All dev/test pairs whose normalized inputs are identical or similar >= threshold."""
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")
    dev_sets = [shingles(e.input) for e in dev]
    test_sets = [shingles(e.input) for e in test]

    frequency: Counter[str] = Counter()
    for s in (*dev_sets, *test_sets):
        frequency.update(s)

    def order(s: frozenset[str]) -> list[str]:
        return sorted(s, key=lambda g: (frequency[g], g))

    index: dict[str, list[int]] = defaultdict(list)
    for j, s in enumerate(test_sets):
        for g in _prefix(order(s), threshold):
            index[g].append(j)

    dev_norm = [normalize(e.input) for e in dev]
    test_norm = [normalize(e.input) for e in test]
    leaks: list[Leak] = []
    for i, s in enumerate(dev_sets):
        candidates = {j for g in _prefix(order(s), threshold) for j in index.get(g, ())}
        for j in sorted(candidates):
            if dev_norm[i] == test_norm[j]:
                leaks.append(Leak(dev[i].id, test[j].id, 1.0, "exact"))
                continue
            sim = jaccard(s, test_sets[j])
            if sim >= threshold:
                leaks.append(Leak(dev[i].id, test[j].id, sim, "near"))
    return leaks
