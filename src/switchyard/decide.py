"""The routing decision: is a cheaper model provably no worse than the reference?

Each candidate gets one of three verdicts against the reference:

  pass                 the one-sided 95% lower bound of (candidate - reference)
                       is above -delta, after Holm correction across candidates
  fail                 the one-sided 95% upper bound is below -delta: clearly worse
  not_enough_evidence  anything else, including too little or unfair data

The chosen model is the cheapest passing candidate, by measured mean list cost
per request, if it is cheaper than the reference. Otherwise the reference stays.
"""

from __future__ import annotations

import dataclasses
import sqlite3
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

from switchyard.stats import McNemar, holm, mcnemar, paired_bootstrap

Verdict = Literal["pass", "fail", "not_enough_evidence"]


@dataclass(frozen=True)
class DecisionConfig:
    delta: float = 0.05  # margin, as a fraction: 0.05 = 5 accuracy points
    confidence: float = 0.95  # one-sided
    min_examples: int = 30
    max_error_rate: float = 0.05
    iterations: int = 10_000
    seed: int = 0

    def __post_init__(self) -> None:
        if not 0 < self.delta < 1:
            raise ValueError("delta must be between 0 and 1")
        if not 0.5 < self.confidence < 1:
            raise ValueError("confidence must be between 0.5 and 1")
        if self.min_examples < 1:
            raise ValueError("min_examples must be at least 1")
        if not 0 <= self.max_error_rate <= 1:
            raise ValueError("max_error_rate must be between 0 and 1")

    @property
    def alpha(self) -> float:
        # Rounded: 1 - 0.95 is 0.050000000000000044 in floating point, which would let
        # a p-value of exactly 0.05 count as "below 0.05".
        return round(1 - self.confidence, 12)


@dataclass(frozen=True)
class Outcomes:
    """One model's results in one run: per example, correctness by repeat number."""

    model: str
    by_example: Mapping[str, Mapping[int, bool]]
    errored: Mapping[str, Mapping[int, bool]]
    mean_list_usd: float | None  # None if any successful call had no known price


def collect(rows: Sequence[sqlite3.Row]) -> dict[str, Outcomes]:
    """Group stored result rows by model."""
    correct: dict[str, dict[str, dict[int, bool]]] = {}
    errored: dict[str, dict[str, dict[int, bool]]] = {}
    costs: dict[str, list[float | None]] = {}
    for r in rows:
        model = r["model"]
        correct.setdefault(model, {}).setdefault(r["example_id"], {})[r["repeat"]] = bool(
            r["correct"]
        )
        failed = r["output"] is None
        errored.setdefault(model, {}).setdefault(r["example_id"], {})[r["repeat"]] = failed
        if not failed:
            costs.setdefault(model, []).append(r["list_usd"])
    out: dict[str, Outcomes] = {}
    for model in sorted(correct):
        known = costs.get(model, [])
        mean = (
            None
            if not known or any(c is None for c in known)
            else sum(float(c) for c in known if c is not None) / len(known)
        )
        out[model] = Outcomes(model, correct[model], errored[model], mean)
    return out


@dataclass(frozen=True)
class Comparison:
    candidate: str
    reference: str
    n: int  # examples compared
    repeats: int
    reference_accuracy: float
    candidate_accuracy: float
    diff: float  # candidate - reference
    lower: float  # one-sided lower bound at the configured confidence
    upper: float  # one-sided upper bound
    p_noninferior: float  # p-value for H0: diff <= -delta
    p_worse: float  # p-value for H0: diff >= -delta
    mcnemar: McNemar | None  # on repeat 0
    verdict: Verdict
    reasons: tuple[str, ...] = ()
    p_adjusted: float | None = None  # Holm, when part of a family
    # True when the data passed every check and the statistical test decided the
    # verdict. Only tested comparisons belong to the Holm family.
    tested: bool = False


def _repeats(outcomes: Outcomes, ids: Collection[str]) -> int | None:
    """The common repeat count over these examples, or None if it is not uniform and complete."""
    counts = set()
    for i in ids:
        reps = outcomes.by_example.get(i)
        if reps is None or set(reps) != set(range(len(reps))):
            return None
        counts.add(len(reps))
    return counts.pop() if len(counts) == 1 else None


def _error_rate(outcomes: Outcomes, ids: Collection[str]) -> float:
    calls = [e for i in ids for e in outcomes.errored[i].values()]
    return sum(calls) / len(calls) if calls else 0.0


def _mean(reps: Mapping[int, bool]) -> float:
    return sum(reps.values()) / len(reps)


def compare(
    reference: Outcomes,
    candidate: Outcomes,
    config: DecisionConfig,
    example_ids: Collection[str] | None = None,
) -> Comparison:
    """Compare one candidate with the reference, without multiple-testing correction."""
    ids = sorted(
        set(reference.by_example) | set(candidate.by_example)
        if example_ids is None
        else set(example_ids)
    )
    reasons: list[str] = []
    missing_ref = [i for i in ids if i not in reference.by_example]
    missing_cand = [i for i in ids if i not in candidate.by_example]
    if missing_ref or missing_cand:
        reasons.append(
            f"models were not run on the same examples "
            f"({len(missing_ref)} missing for the reference, "
            f"{len(missing_cand)} for the candidate)"
        )
        ids = [i for i in ids if i in reference.by_example and i in candidate.by_example]

    ref_reps = _repeats(reference, ids)
    cand_reps = _repeats(candidate, ids)
    if ids and (ref_reps is None or ref_reps != cand_reps):
        reasons.append("repeats are incomplete or differ between the two models")

    n = len(ids)
    if n < config.min_examples:
        reasons.append(f"only {n} examples; at least {config.min_examples} are needed")
    for label, outcomes in (("reference", reference), ("candidate", candidate)):
        rate = _error_rate(outcomes, ids)
        if rate > config.max_error_rate:
            reasons.append(
                f"{label} errored on {rate:.1%} of calls (limit {config.max_error_rate:.0%})"
            )

    if n == 0:
        return Comparison(
            candidate.model, reference.model, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, None,
            "not_enough_evidence", tuple(reasons),
        )  # fmt: skip

    ref_scores = [_mean(reference.by_example[i]) for i in ids]
    cand_scores = [_mean(candidate.by_example[i]) for i in ids]
    boot = paired_bootstrap(ref_scores, cand_scores, iterations=config.iterations, seed=config.seed)
    p_ni = boot.p_not_noninferior(config.delta)
    p_worse = boot.p_not_worse_than_margin(config.delta)
    # McNemar needs one outcome per example: the first repeat, where both models have it.
    first = [
        (reference.by_example[i][0], candidate.by_example[i][0])
        for i in ids
        if 0 in reference.by_example[i] and 0 in candidate.by_example[i]
    ]
    test = mcnemar([r for r, _ in first], [c for _, c in first])

    verdict: Verdict
    tested = not reasons
    if not tested:
        verdict = "not_enough_evidence"
    elif p_ni < config.alpha:
        verdict = "pass"
    elif p_worse < config.alpha:
        verdict = "fail"
    else:
        verdict = "not_enough_evidence"
        reasons.append(
            f"the interval [{boot.lower(config.confidence):+.3f}, "
            f"{boot.upper(config.confidence):+.3f}] includes -{config.delta:.3f}"
        )
    return Comparison(
        candidate=candidate.model,
        reference=reference.model,
        n=n,
        repeats=ref_reps or 0,
        reference_accuracy=sum(ref_scores) / n,
        candidate_accuracy=sum(cand_scores) / n,
        diff=boot.diff,
        lower=boot.lower(config.confidence),
        upper=boot.upper(config.confidence),
        p_noninferior=p_ni,
        p_worse=p_worse,
        mcnemar=test,
        verdict=verdict,
        reasons=tuple(reasons),
        tested=tested,
    )


@dataclass(frozen=True)
class Decision:
    reference: str
    chosen: str
    fallbacks: tuple[str, ...]
    reason: str
    comparisons: tuple[Comparison, ...]
    costs: Mapping[str, float | None]
    config: DecisionConfig = field(default_factory=DecisionConfig)


def decide(
    outcomes: Mapping[str, Outcomes],
    reference: str,
    config: DecisionConfig,
) -> Decision:
    if reference not in outcomes:
        raise ValueError(f"reference {reference!r} has no results in this run")
    candidates = [m for m in sorted(outcomes) if m != reference]
    raw = [compare(outcomes[reference], outcomes[c], config) for c in candidates]

    # Holm across every candidate that got as far as a test, so three tries
    # do not get three chances to pass by luck.
    family = {c.candidate: c.p_noninferior for c in raw if c.tested}
    adjusted = holm(family)
    comparisons: list[Comparison] = []
    for c in raw:
        if c.candidate not in adjusted:
            comparisons.append(c)
            continue
        p_adj = adjusted[c.candidate]
        if c.verdict == "pass" and p_adj >= config.alpha:
            comparisons.append(
                dataclasses.replace(
                    c,
                    verdict="not_enough_evidence",
                    reasons=(
                        f"passes alone (p={c.p_noninferior:.4f}) but not after Holm correction "
                        f"across {len(adjusted)} candidates (p={p_adj:.4f})",
                    ),
                    p_adjusted=p_adj,
                )
            )
        else:
            comparisons.append(dataclasses.replace(c, p_adjusted=p_adj))

    costs = {m: o.mean_list_usd for m, o in outcomes.items()}
    known = {m: c for m, c in costs.items() if c is not None}
    ref_cost = costs[reference]
    passing = [c.candidate for c in comparisons if c.verdict == "pass"]
    priced = sorted((m for m in passing if m in known), key=lambda m: (known[m], m))
    cheaper = [m for m in priced if ref_cost is not None and known[m] < ref_cost]

    if cheaper:
        chosen = cheaper[0]
        reason = (
            f"{chosen} is no worse than {reference} by more than "
            f"{config.delta:.0%} at {config.confidence:.0%} confidence, and costs less"
        )
    elif not passing:
        chosen = reference
        reason = "no candidate was shown to be no worse; keeping the reference"
    elif not priced:
        chosen = reference
        reason = "candidates that pass have no known cost, so none can be shown to be cheaper"
    elif ref_cost is None:
        chosen = reference
        reason = "the reference's cost is unknown, so no candidate can be shown to be cheaper"
    else:
        chosen = reference
        reason = "candidates that pass are not cheaper than the reference"

    fallbacks = tuple(m for m in priced if m != chosen) + (
        (reference,) if chosen != reference else ()
    )
    return Decision(reference, chosen, fallbacks, reason, tuple(comparisons), costs, config)


def compare_slices(
    outcomes: Mapping[str, Outcomes],
    reference: str,
    slices: Mapping[str, Collection[str]],
    config: DecisionConfig,
) -> dict[str, list[Comparison]]:
    """Per-slice comparisons for every candidate. Descriptive: no Holm correction."""
    report: dict[str, list[Comparison]] = {}
    for name in sorted(slices):
        ids = slices[name]
        report[name] = [
            compare(outcomes[reference], outcomes[m], config, ids)
            for m in sorted(outcomes)
            if m != reference
        ]
    return report
