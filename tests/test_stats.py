"""Statistics: known textbook values, properties, and simulated coverage and power."""

from __future__ import annotations

import random

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from switchyard.stats import (
    discordance_variance,
    exact_binomial_two_sided,
    holm,
    mcnemar,
    paired_bootstrap,
    quantile,
    sample_size_noninferiority,
    variance,
    wilson,
)

# ---- known values ----


def test_wilson_matches_published_values() -> None:
    lo, hi = wilson(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-4) and hi == pytest.approx(0.7634, abs=1e-4)
    assert wilson(0, 10)[0] == 0.0 and wilson(10, 10)[1] == 1.0
    with pytest.raises(ValueError):
        wilson(1, 0)
    with pytest.raises(ValueError):
        wilson(11, 10)


def test_exact_binomial_matches_hand_calculation() -> None:
    # P(X <= 1) for Binomial(10, 1/2) is 11/1024; two-sided doubles it.
    assert exact_binomial_two_sided(1, 10) == pytest.approx(22 / 1024)
    assert exact_binomial_two_sided(9, 10) == pytest.approx(22 / 1024)
    assert exact_binomial_two_sided(5, 10) == 1.0
    assert exact_binomial_two_sided(0, 0) == 1.0


def test_mcnemar_uses_only_discordant_examples() -> None:
    # 2 examples only the reference got right, 8 only the candidate, 90 agree.
    ref = [True] * 2 + [False] * 8 + [True] * 50 + [False] * 40
    cand = [False] * 2 + [True] * 8 + [True] * 50 + [False] * 40
    result = mcnemar(ref, cand)
    assert (result.reference_only, result.candidate_only) == (2, 8)
    assert result.p_value == pytest.approx(2 * (1 + 10 + 45) / 1024)
    with pytest.raises(ValueError):
        mcnemar([True], [True, False])


def test_holm_adjustment_by_hand() -> None:
    adjusted = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    # sorted: a 0.01*3 = 0.03, c 0.03*2 = 0.06, b max(0.06, 0.04*1) = 0.06
    assert adjusted == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})
    assert holm({}) == {}
    assert holm({"only": 0.7}) == {"only": 0.7}
    assert holm({"x": 0.9, "y": 0.8})["x"] == 1.0  # capped at 1


def test_sample_size_by_hand() -> None:
    # (1.6449 + 0.8416)^2 * 0.15 / 0.05^2 = 370.95 -> 371
    assert sample_size_noninferiority(0.15, 0.05) == 371
    assert sample_size_noninferiority(0.15, 0.05, true_diff=0.02) < 371  # easier if better
    assert sample_size_noninferiority(0.0, 0.05) == 1
    with pytest.raises(ValueError):
        sample_size_noninferiority(0.15, 0.0)
    with pytest.raises(ValueError):
        sample_size_noninferiority(0.15, 0.05, true_diff=-0.05)
    with pytest.raises(ValueError):
        sample_size_noninferiority(-1.0, 0.05)


def test_discordance_variance_matches_direct_variance() -> None:
    # 10 examples: d = +1 twice, -1 once, 0 otherwise
    d = [1.0, 1.0, -1.0] + [0.0] * 7
    population = sum(x * x for x in d) / 10 - (sum(d) / 10) ** 2
    assert discordance_variance(0.1, 0.2) == pytest.approx(population)
    assert variance([1.0]) == 0.0
    assert variance([1.0, 3.0]) == 2.0


def test_quantile_interpolates() -> None:
    assert quantile([0.0, 10.0], 0.25) == 2.5
    assert quantile([3.0], 0.9) == 3.0
    with pytest.raises(ValueError):
        quantile([], 0.5)


def test_bootstrap_input_checks() -> None:
    with pytest.raises(ValueError):
        paired_bootstrap([1.0], [1.0, 0.0])
    with pytest.raises(ValueError):
        paired_bootstrap([], [])
    with pytest.raises(ValueError):
        paired_bootstrap([1.0], [1.0], iterations=0)


def test_identical_models_cannot_be_shown_worse() -> None:
    boot = paired_bootstrap([1.0, 0.0, 1.0], [1.0, 0.0, 1.0], iterations=200)
    assert boot.diff == 0 and boot.lower() == 0 and boot.upper() == 0
    assert boot.p_not_noninferior(0.05) == pytest.approx(1 / 201)
    assert boot.p_not_worse_than_margin(0.05) == 1.0


def test_bootstrap_is_reproducible_with_a_seed() -> None:
    a = [random.Random(1).random() for _ in range(50)]
    b = [random.Random(2).random() for _ in range(50)]
    assert paired_bootstrap(a, b, iterations=300, seed=7) == paired_bootstrap(
        a, b, iterations=300, seed=7
    )


# ---- properties ----

scores = st.lists(st.sampled_from([0.0, 0.5, 1.0]), min_size=1, max_size=40)


@settings(max_examples=60, deadline=None)
@given(data=st.data(), ref=scores)
def test_swapping_models_negates_the_difference(data: st.DataObject, ref: list[float]) -> None:
    cand = data.draw(
        st.lists(st.sampled_from([0.0, 0.5, 1.0]), min_size=len(ref), max_size=len(ref))
    )
    forward = paired_bootstrap(ref, cand, iterations=200, seed=3)
    backward = paired_bootstrap(cand, ref, iterations=200, seed=3)
    assert forward.diff == pytest.approx(-backward.diff)
    assert forward.lower() == pytest.approx(-backward.upper())
    assert -1.0 <= forward.lower() <= forward.upper() <= 1.0


@settings(max_examples=60, deadline=None)
@given(data=st.data(), ref=scores, d1=st.floats(0.0, 0.5), d2=st.floats(0.0, 0.5))
def test_a_wider_margin_never_makes_passing_harder(
    data: st.DataObject, ref: list[float], d1: float, d2: float
) -> None:
    cand = data.draw(
        st.lists(st.sampled_from([0.0, 0.5, 1.0]), min_size=len(ref), max_size=len(ref))
    )
    boot = paired_bootstrap(ref, cand, iterations=200, seed=5)
    small, large = sorted((d1, d2))
    assert boot.p_not_noninferior(large) <= boot.p_not_noninferior(small)
    assert boot.p_not_worse_than_margin(large) >= boot.p_not_worse_than_margin(small)


@settings(max_examples=60, deadline=None)
@given(ps=st.dictionaries(st.text(min_size=1, max_size=4), st.floats(0.0, 1.0), max_size=6))
def test_holm_never_lowers_a_p_value_and_keeps_order(ps: dict[str, float]) -> None:
    adjusted = holm(ps)
    assert adjusted.keys() == ps.keys()
    for name, p in ps.items():
        assert p <= adjusted[name] <= 1.0
    ordered = sorted(ps, key=lambda k: (ps[k], k))
    assert [adjusted[k] for k in ordered] == sorted(adjusted[k] for k in ordered)


# ---- simulation: does a 95% bound behave like a 95% bound? ----


def simulate_pairs(
    rng: random.Random, n: int, ref_only: float, cand_only: float
) -> tuple[list[float], list[float]]:
    """Per-example outcomes with chosen discordance rates; agreements split 80/20."""
    ref, cand = [], []
    for _ in range(n):
        u = rng.random()
        if u < ref_only:
            ref.append(1.0)
            cand.append(0.0)
        elif u < ref_only + cand_only:
            ref.append(0.0)
            cand.append(1.0)
        else:
            both = 1.0 if rng.random() < 0.8 else 0.0
            ref.append(both)
            cand.append(both)
    return ref, cand


def test_one_sided_bounds_cover_the_true_difference_about_95_percent() -> None:
    rng = random.Random(2026)
    ref_only, cand_only = 0.10, 0.06  # true difference = -0.04
    true_diff = cand_only - ref_only
    sims, below, above = 300, 0, 0
    for i in range(sims):
        ref, cand = simulate_pairs(rng, 120, ref_only, cand_only)
        boot = paired_bootstrap(ref, cand, iterations=400, seed=i)
        below += boot.lower() <= true_diff
        above += boot.upper() >= true_diff
    # Each one-sided 95% bound should hold about 95% of the time.
    # With 300 simulations the standard error is about 1.3 points.
    assert 0.91 <= below / sims <= 0.99
    assert 0.91 <= above / sims <= 0.99


def test_computed_sample_size_gives_about_80_percent_power() -> None:
    rng = random.Random(77)
    ref_only = cand_only = 0.075  # equally good; variance 0.15
    delta = 0.10
    n = sample_size_noninferiority(discordance_variance(ref_only, cand_only), delta)
    assert n == 93
    sims, passed = 300, 0
    for i in range(sims):
        ref, cand = simulate_pairs(rng, n, ref_only, cand_only)
        passed += paired_bootstrap(ref, cand, iterations=400, seed=i).lower() > -delta
    assert 0.72 <= passed / sims <= 0.88
