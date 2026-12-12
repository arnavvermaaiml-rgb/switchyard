"""The routing decision: verdicts, guard conditions, Holm correction and model choice."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from switchyard.decide import (
    Comparison,
    Decision,
    DecisionConfig,
    Outcomes,
    collect,
    compare,
    compare_slices,
    decide,
)
from switchyard.store import ResultRow, Store
from tests.builders import flat, outcomes, pattern

FAST = DecisionConfig(iterations=2000)


# ---- verdicts ----


def test_equal_models_on_enough_data_pass() -> None:
    ref = outcomes("ref", flat([True] * 200))
    result = compare(ref, outcomes("cand", flat([True] * 200)), FAST)
    assert result.verdict == "pass" and result.reasons == ()
    assert (result.n, result.repeats, result.diff) == (200, 1, 0.0)
    assert result.reference_accuracy == result.candidate_accuracy == 1.0


def test_clearly_worse_model_fails() -> None:
    cand = [i % 2 == 0 for i in range(200)]
    result = compare(outcomes("ref", flat([True] * 200)), outcomes("cand", flat(cand)), FAST)
    assert result.verdict == "fail" and result.reasons == ()
    assert result.diff == pytest.approx(-0.5)
    assert -1.0 < result.lower < result.diff < result.upper < -FAST.delta
    assert result.p_worse < FAST.alpha and result.p_noninferior > 0.5
    assert (result.reference, result.candidate) == ("ref", "cand")
    assert result.mcnemar is not None
    assert (result.mcnemar.reference_only, result.mcnemar.candidate_only) == (100, 0)


def test_p_value_must_be_strictly_below_alpha() -> None:
    # With 19 resamples, identical models give p = (0 + 1) / (19 + 1) = 0.05 exactly.
    edge = DecisionConfig(iterations=19)
    same = flat([True] * 40)
    result = compare(outcomes("r", same), outcomes("c", same), edge)
    assert result.p_noninferior == pytest.approx(0.05)
    assert result.verdict == "not_enough_evidence"
    # One more resample and p = 1/21 < 0.05 passes. This also proves iterations is used.
    assert (
        compare(outcomes("r", same), outcomes("c", same), DecisionConfig(iterations=20)).verdict
        == "pass"
    )


def test_fail_also_needs_p_strictly_below_alpha() -> None:
    worse = [False] * 40
    edge = compare(
        outcomes("r", flat([True] * 40)), outcomes("c", flat(worse)), DecisionConfig(iterations=19)
    )
    assert edge.p_worse == pytest.approx(0.05) and edge.verdict == "not_enough_evidence"
    more = compare(
        outcomes("r", flat([True] * 40)), outcomes("c", flat(worse)), DecisionConfig(iterations=20)
    )
    assert more.verdict == "fail"


def test_the_seed_makes_results_repeatable() -> None:
    ref, cand = pattern(100, wrong=6, right_where_ref_wrong=3)

    def run(seed: int) -> Comparison:
        cfg = DecisionConfig(iterations=300, seed=seed)
        return compare(outcomes("r", flat(ref)), outcomes("c", flat(cand)), cfg)

    assert run(1) == run(1)
    assert run(1).p_noninferior != run(2).p_noninferior


def test_noisy_small_difference_is_not_enough_evidence() -> None:
    ref, cand = pattern(100, wrong=4)  # 4 points worse, delta 5: interval straddles -0.05
    result = compare(outcomes("ref", flat(ref)), outcomes("cand", flat(cand)), FAST)
    assert result.verdict == "not_enough_evidence"
    assert result.reasons == (
        f"the interval [{result.lower:+.3f}, {result.upper:+.3f}] includes -0.050",
    )
    assert result.lower < -FAST.delta < result.upper


def test_mcnemar_uses_the_first_repeat() -> None:
    ref = [[True, False]] * 40
    cand = [[False, True]] * 40
    result = compare(outcomes("ref", ref), outcomes("cand", cand), FAST)
    assert result.mcnemar is not None
    assert (result.mcnemar.reference_only, result.mcnemar.candidate_only) == (40, 0)
    assert result.repeats == 2 and result.diff == 0.0  # averaged over repeats: equal
    assert result.reference_accuracy == result.candidate_accuracy == 0.5


# ---- guard conditions, with their exact boundaries ----


def test_minimum_examples_boundary() -> None:
    at_limit = compare(outcomes("r", flat([True] * 30)), outcomes("c", flat([True] * 30)), FAST)
    assert at_limit.verdict == "pass"
    below = compare(outcomes("r", flat([True] * 29)), outcomes("c", flat([True] * 29)), FAST)
    assert below.verdict == "not_enough_evidence"
    assert below.reasons == ("only 29 examples; at least 30 are needed",)


def test_error_rate_boundary() -> None:
    ref = outcomes("r", flat([True] * 40))
    at_limit = compare(ref, outcomes("c", flat([True] * 40), errors=[0, 1]), FAST)  # 5.0%
    assert not any("errored" in r for r in at_limit.reasons)
    over = compare(ref, outcomes("c", flat([True] * 40), errors=[0, 1, 2]), FAST)  # 7.5%
    assert over.verdict == "not_enough_evidence"
    assert over.reasons == ("candidate errored on 7.5% of calls (limit 5%)",)
    ref_bad = compare(outcomes("r", flat([True] * 40), errors=[0, 1, 2]), ref, FAST)
    assert ref_bad.reasons == ("reference errored on 7.5% of calls (limit 5%)",)


def test_models_on_different_examples_are_not_compared() -> None:
    ref = outcomes("r", flat([True] * 40))
    cand = outcomes("c", flat([True] * 38))
    result = compare(ref, cand, FAST)
    assert result.verdict == "not_enough_evidence"
    assert (
        "not run on the same examples (0 missing for the reference, 2 for the candidate)"
        in (result.reasons[0])
    )
    assert result.n == 38


def test_incomplete_or_mismatched_repeats_are_not_compared() -> None:
    ref = outcomes("r", [[True, True]] * 40)
    cand = outcomes("c", [[True]] * 40)
    mismatched = compare(ref, cand, FAST)
    assert mismatched.reasons == ("repeats are incomplete or differ between the two models",)
    assert not mismatched.tested
    gappy = Outcomes(
        "c",
        {f"e{i:03d}": {0: True, 2: True} for i in range(40)},
        {f"e{i:03d}": {0: False, 2: False} for i in range(40)},
        1.0,
    )
    gap = compare(gappy, ref, FAST)  # the reference has the gaps
    assert gap.verdict == "not_enough_evidence" and gap.repeats == 0
    no_first = Outcomes(
        "c",
        {f"e{i:03d}": {1: True} for i in range(40)},
        {f"e{i:03d}": {1: False} for i in range(40)},
        1.0,
    )
    missing = compare(ref, no_first, FAST)
    assert missing.mcnemar is not None and missing.mcnemar.p_value == 1.0  # nothing to pair


def test_no_shared_examples_is_not_enough_evidence() -> None:
    result = compare(outcomes("r", flat([True])), outcomes("c", flat([True])), FAST, ["zzz"])
    assert result == Comparison(
        candidate="c", reference="r", n=0, repeats=0, reference_accuracy=0.0,
        candidate_accuracy=0.0, diff=0.0, lower=0.0, upper=0.0, p_noninferior=1.0,
        p_worse=1.0, mcnemar=None, verdict="not_enough_evidence",
        reasons=(
            "models were not run on the same examples (1 missing for the reference, "
            "1 for the candidate)",
            "only 0 examples; at least 30 are needed",
        ),
    )  # fmt: skip


def test_config_is_validated() -> None:
    for bad, message in (
        ({"delta": 0.0}, "delta must be between 0 and 1"),
        ({"delta": 1.0}, "delta must be between 0 and 1"),
        ({"confidence": 0.5}, r"confidence must be between 0\.5 and 1"),
        ({"confidence": 1.0}, r"confidence must be between 0\.5 and 1"),
        ({"min_examples": 0}, "min_examples must be at least 1"),
        ({"max_error_rate": -0.1}, "max_error_rate must be between 0 and 1"),
        ({"max_error_rate": 1.1}, "max_error_rate must be between 0 and 1"),
    ):
        with pytest.raises(ValueError, match=f"^{message}$"):
            DecisionConfig(**bad)
    assert DecisionConfig(confidence=0.9).alpha == pytest.approx(0.1)
    assert DecisionConfig().alpha == 0.05  # exactly, not 0.050000000000000044
    edges = DecisionConfig(min_examples=1, max_error_rate=1.0, delta=0.5)
    assert (edges.min_examples, edges.max_error_rate) == (1, 1.0)
    assert DecisionConfig(max_error_rate=0.0).max_error_rate == 0.0


# ---- the family decision ----


def test_cheapest_passing_candidate_is_chosen_with_fallbacks() -> None:
    good = flat([True] * 200)
    # Names sort the opposite way to costs, so a sort by name would pick wrongly.
    result = decide(
        {
            "ref": outcomes("ref", good, cost=10.0),
            "aaa": outcomes("aaa", good, cost=5.0),
            "zzz": outcomes("zzz", good, cost=1.0),
            "bad": outcomes("bad", flat([i % 2 == 0 for i in range(200)]), cost=0.1),
        },
        "ref",
        FAST,
    )
    assert (result.reference, result.chosen, result.config) == ("ref", "zzz", FAST)
    assert result.fallbacks == ("aaa", "ref")
    verdicts = {c.candidate: c.verdict for c in result.comparisons}
    assert verdicts == {"aaa": "pass", "bad": "fail", "zzz": "pass"}
    assert result.reason == (
        "zzz is no worse than ref by more than 5% at 95% confidence, and costs less"
    )
    assert all(c.p_adjusted is not None for c in result.comparisons)
    assert result.costs == {"ref": 10.0, "aaa": 5.0, "zzz": 1.0, "bad": 0.1}


def test_holm_boundary_is_strict() -> None:
    # 39 resamples: each identical candidate alone has p = 1/40 = 0.025 and passes.
    # Holm doubles the smaller p for a family of two: exactly 0.05, which must not pass.
    same = flat([True] * 40)
    cfg = DecisionConfig(iterations=39)
    result = decide(
        {
            "ref": outcomes("ref", same, cost=2.0),
            "a": outcomes("a", same, cost=1.0),
            "b": outcomes("b", same, cost=1.0),
        },
        "ref",
        cfg,
    )
    for c in result.comparisons:
        assert c.p_noninferior == pytest.approx(0.025) and c.p_adjusted == pytest.approx(0.05)
        assert c.verdict == "not_enough_evidence"
    assert result.chosen == "ref"


def test_holm_turns_two_lucky_passes_into_not_enough_evidence() -> None:
    ref, cand = pattern(200, wrong=5)
    alone = compare(outcomes("ref", flat(ref)), outcomes("a", flat(cand)), FAST)
    assert alone.verdict == "pass" and 0.025 < alone.p_noninferior < 0.05  # precondition
    result = decide(
        {
            "ref": outcomes("ref", flat(ref), cost=2.0),
            "a": outcomes("a", flat(cand), cost=1.0),
            "b": outcomes("b", flat(cand), cost=1.0),
        },
        "ref",
        FAST,
    )
    assert result.chosen == "ref" and result.fallbacks == ()
    for c in result.comparisons:
        assert c.verdict == "not_enough_evidence"
        assert "not after Holm correction across 2 candidates" in c.reasons[0]
        assert c.p_adjusted is not None and c.p_adjusted >= FAST.alpha


def test_a_candidate_whose_interval_crosses_the_margin_still_counts_in_holm() -> None:
    # Regression: a tested candidate with a 'not enough evidence' verdict used to be
    # dropped from the Holm family, which made the correction too lenient.
    ref, near = pattern(200, wrong=5)  # p between 0.025 and 0.05 on its own
    _, unclear = pattern(200, wrong=9)  # interval crosses -delta
    result = decide(
        {
            "ref": outcomes("ref", flat(ref), cost=2.0),
            "near": outcomes("near", flat(near), cost=1.0),
            "unclear": outcomes("unclear", flat(unclear), cost=1.0),
        },
        "ref",
        FAST,
    )
    by_name = {c.candidate: c for c in result.comparisons}
    assert by_name["unclear"].tested and by_name["unclear"].p_adjusted is not None
    assert by_name["near"].verdict == "not_enough_evidence"
    assert "across 2 candidates" in by_name["near"].reasons[0]
    assert result.chosen == "ref"


def test_candidate_with_a_guard_failure_is_left_out_of_holm() -> None:
    result = decide(
        {
            "ref": outcomes("ref", flat([True] * 40), cost=2.0),
            "ok": outcomes("ok", flat([True] * 40), cost=1.0),
            "a_short": outcomes("a_short", flat([True] * 10), cost=0.5),  # sorts first
        },
        "ref",
        FAST,
    )
    by_name = {c.candidate: c for c in result.comparisons}
    assert list(by_name) == ["a_short", "ok"]  # every candidate is reported
    assert by_name["a_short"].p_adjusted is None
    assert by_name["ok"].p_adjusted == by_name["ok"].p_noninferior  # a family of one
    assert result.chosen == "ok"


def test_equal_cost_is_not_cheaper() -> None:
    good = flat([True] * 100)
    result = decide(
        {"ref": outcomes("ref", good, cost=1.0), "c": outcomes("c", good, cost=1.0)},
        "ref",
        FAST,
    )
    assert result.chosen == "ref"
    assert result.reason == "candidates that pass are not cheaper than the reference"
    assert result.fallbacks == ("c",)


def test_unknown_costs_never_win() -> None:
    good = flat([True] * 100)
    unknown_ref = decide(
        {"ref": outcomes("ref", good, cost=None), "c": outcomes("c", good, cost=0.1)},
        "ref",
        FAST,
    )
    assert unknown_ref.chosen == "ref"
    assert unknown_ref.reason == (
        "the reference's cost is unknown, so no candidate can be shown to be cheaper"
    )
    unknown_cand = decide(
        {"ref": outcomes("ref", good, cost=1.0), "c": outcomes("c", good, cost=None)},
        "ref",
        FAST,
    )
    assert unknown_cand.chosen == "ref" and unknown_cand.fallbacks == ()
    assert unknown_cand.reason == (
        "candidates that pass have no known cost, so none can be shown to be cheaper"
    )


def test_nothing_passes_keeps_the_reference() -> None:
    result = decide(
        {
            "ref": outcomes("ref", flat([True] * 100)),
            "c": outcomes("c", flat([False] * 100), cost=0.1),
        },
        "ref",
        FAST,
    )
    assert result.chosen == "ref" and result.fallbacks == ()
    assert result.reason == "no candidate was shown to be no worse; keeping the reference"


def test_unknown_reference_is_an_error() -> None:
    with pytest.raises(ValueError, match="no results"):
        decide({"a": outcomes("a", flat([True]))}, "missing", FAST)


def test_slices_are_compared_separately_and_need_enough_examples() -> None:
    model_outcomes = {
        "ref": outcomes("ref", flat([True] * 100)),
        "c": outcomes("c", flat([True] * 60 + [False] * 40)),
    }
    slices = {"typo": [f"e{i:03d}" for i in range(60, 100)], "tiny": ["e000", "e001"]}
    report = compare_slices(model_outcomes, "ref", slices, FAST)
    assert list(report) == ["tiny", "typo"]
    assert report["typo"][0].verdict == "fail" and report["typo"][0].n == 40
    assert report["tiny"][0].verdict == "not_enough_evidence"


# ---- reading stored rows ----


def row(
    model: str,
    ex: str,
    rep: int,
    correct: bool,
    *,
    output: str | None = "x",
    usd: float | None = 0.002,
) -> ResultRow:
    return ResultRow(
        run_id="r",
        example_id=ex,
        model=model,
        repeat=rep,
        output=output,
        parsed=None,
        score=float(correct),
        correct=correct,
        error=None if output else "ProviderTimeout",
        attempts=1,
        input_tokens=10,
        output_tokens=2,
        usage_estimated=False,
        list_usd=None if output is None else usd,
        billed_usd=0.0,
        latency_ms=5.0,
        finish_reason="stop",
        cached=False,
    )


def test_collect_groups_rows_and_averages_known_costs() -> None:
    store = Store(":memory:")
    for r in (
        row("a", "e1", 0, True, usd=0.001),
        row("a", "e1", 1, False, usd=0.003),
        row("a", "e2", 0, False, output=None),
        row("b", "e1", 0, True, usd=None),
    ):
        store.save_result(r)
    got = collect(store.results("r"))
    assert list(got) == ["a", "b"] and (got["a"].model, got["b"].model) == ("a", "b")
    assert got["a"].by_example == {"e1": {0: True, 1: False}, "e2": {0: False}}
    assert got["a"].errored["e2"] == {0: True}
    assert got["a"].mean_list_usd == pytest.approx(0.002)  # errored rows carry no cost
    assert got["b"].mean_list_usd is None


def test_a_model_with_only_errors_has_unknown_cost() -> None:
    store = Store(":memory:")
    store.save_result(row("a", "e1", 0, False, output=None))
    assert collect(store.results("r"))["a"].mean_list_usd is None


# ---- properties of the whole decision ----


@settings(max_examples=40, deadline=None)
@given(
    accs=st.lists(st.floats(0.5, 1.0), min_size=1, max_size=3),
    costs=st.lists(st.one_of(st.none(), st.floats(0.01, 5.0)), min_size=4, max_size=4),
    seed=st.integers(0, 50),
)
def test_decision_invariants(accs: list[float], costs: list[float | None], seed: int) -> None:
    import random

    rng = random.Random(seed)
    n = 60
    models = {"ref": outcomes("ref", flat([rng.random() < 0.9 for _ in range(n)]), costs[0])}
    for i, acc in enumerate(accs):
        name = f"c{i}"
        models[name] = outcomes(name, flat([rng.random() < acc for _ in range(n)]), costs[i + 1])
    result: Decision = decide(models, "ref", DecisionConfig(iterations=300))
    passing = {c.candidate for c in result.comparisons if c.verdict == "pass"}
    assert result.chosen in passing | {"ref"}
    for c in result.comparisons:
        if c.verdict == "pass":
            assert c.p_adjusted is not None and c.p_adjusted < 0.05
    if result.chosen != "ref":
        chosen_cost, ref_cost = result.costs[result.chosen], result.costs["ref"]
        assert chosen_cost is not None and ref_cost is not None and chosen_cost < ref_cost
        assert result.fallbacks[-1] == "ref"
    assert result.chosen not in result.fallbacks
