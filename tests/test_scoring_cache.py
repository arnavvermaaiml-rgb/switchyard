from __future__ import annotations

import json

import pytest
from hypothesis import given
from hypothesis import strategies as st

from switchyard.cache import ResponseCache, cache_key
from switchyard.data.schema import Manifest, Scalar
from switchyard.providers.base import ChatMessage, Completion, CompletionRequest
from switchyard.scoring import (
    extract_label,
    parse_json_object,
    score,
    score_exact,
    score_json_fields,
    score_label,
)
from switchyard.store import Store

LABELS = ("card_arrival", "card_arrival_delay", "top_up_failed", "refund_not_showing_up")


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ("card_arrival", "card_arrival"),
        ("  `card_arrival`. ", "card_arrival"),
        ("Label: top_up_failed", "top_up_failed"),
        ("CARD_ARRIVAL", "card_arrival"),
        ("The intent is refund_not_showing_up.", "refund_not_showing_up"),
        ("card_arrival_delay", "card_arrival_delay"),  # longer label, not its prefix
        ("card_arrival or top_up_failed", None),  # two labels: refuse to guess
        ("something else", None),
        ("", None),
    ],
)
def test_extract_label(output: str, expected: str | None) -> None:
    assert extract_label(output, LABELS) == expected


@given(label=st.sampled_from(LABELS))
def test_a_bare_label_always_scores_itself(label: str) -> None:
    s = score_label(label, label, LABELS)
    assert s.correct and s.value == 1.0


def test_wrong_and_invalid_labels() -> None:
    assert not score_label("card_arrival", "top_up_failed", LABELS).correct
    s = score_label("dunno", "top_up_failed", LABELS)
    assert (s.value, s.note) == (0.0, "no single valid label")


def test_exact_match_ignores_case_and_spacing() -> None:
    assert score_exact("  Hello   World ", "hello world").correct
    assert not score_exact("hello", "world").correct


@pytest.mark.parametrize(
    "output",
    [
        '{"amount": 500, "currency": "INR"}',
        'Sure! ```json\n{"amount": 500, "currency": "inr"}\n``` hope that helps',
        'Here it is: {"amount": 500.0, "currency": "INR"} done',
    ],
)
def test_json_fields_parsed_from_messy_output(output: str) -> None:
    s = score_json_fields(output, {"amount": 500, "currency": "INR"})
    assert s.correct and s.value == 1.0


def test_json_partial_extra_and_missing_fields() -> None:
    gold: dict[str, Scalar] = {"amount": 500, "currency": "INR", "negated": False}
    partial = score_json_fields('{"amount": 5000, "currency": "INR", "negated": false}', gold)
    assert not partial.correct and partial.value == pytest.approx(2 / 3)
    extra = score_json_fields('{"amount": 500, "currency": "INR", "negated": false, "x": 1}', gold)
    assert not extra.correct and 0 < extra.value < 1
    assert not score_json_fields('{"negated": 0}', gold).correct  # 0 is not False
    assert score_json_fields("no json", gold).note == "no JSON object"
    assert score_json_fields("[1, 2]", gold).note == "no JSON object"
    assert score_json_fields("{}", {}).value == 1.0
    assert score_json_fields("{}", gold).value == 0.0
    assert score_json_fields('{"a": null}', {"a": None}).correct


@given(
    gold=st.dictionaries(
        st.text(min_size=1, max_size=5),
        st.none() | st.booleans() | st.integers() | st.text(max_size=8),
        max_size=5,
    ),
    noise=st.dictionaries(st.text(min_size=1, max_size=5), st.integers(), max_size=3),
)
def test_json_score_is_bounded_and_perfect_on_gold(
    gold: dict[str, Scalar], noise: dict[str, int]
) -> None:
    perfect = score_json_fields(json.dumps(gold), gold)
    assert perfect.correct and perfect.value == 1.0
    noisy = score_json_fields(json.dumps({**gold, **noise}), gold)
    assert 0.0 <= noisy.value <= 1.0


def test_parse_json_object_skips_bad_fences() -> None:
    assert parse_json_object('```json\n{bad}\n``` then {"a": 1}') == {"a": 1}
    assert parse_json_object("} backwards {") is None


def manifest(task: str) -> Manifest:
    return Manifest(
        name="t",
        task=task,
        description="d",
        source="s",
        license="l",
        labels=LABELS if task == "classification" else None,
        prompt_template="{input}",
    )


def test_score_dispatches_by_task_and_fails_truncated() -> None:
    assert score(manifest("classification"), "top_up_failed", "top_up_failed", "stop").correct
    assert score(manifest("extraction"), '{"a": 1}', {"a": 1}, "stop").correct
    assert score(manifest("generation"), "Hi", "hi", "stop").correct
    cut = score(manifest("classification"), "top_up_failed", "top_up_failed", "length")
    assert (cut.correct, cut.note) == (False, "truncated")


# ---- cache ----

REQ = CompletionRequest(model="m", messages=(ChatMessage(role="user", content="q"),), seed=1)
DONE = Completion(
    model="m",
    text="a",
    input_tokens=3,
    output_tokens=1,
    cost_usd=0.5,
    latency_ms=120.0,
    usage_estimated=True,
)


def test_cache_round_trip_and_key_sensitivity() -> None:
    cache = ResponseCache(Store(":memory:"))
    assert cache.get("p:m", REQ) is None
    cache.put("p:m", REQ, DONE)
    hit = cache.get("p:m", REQ)
    assert hit is not None
    assert (hit.text, hit.input_tokens, hit.latency_ms, hit.cost_usd) == ("a", 3, 120.0, 0.0)
    assert hit.usage_estimated
    assert cache.get("p:other", REQ) is None
    for change in (
        {"seed": 2},
        {"temperature": 0.7},
        {"max_tokens": 9},
        {"extra": (("reasoning_effort", "low"),)},
    ):
        assert cache_key("p:m", REQ.model_copy(update=change)) != cache_key("p:m", REQ)


def test_truncated_answers_are_not_cached() -> None:
    cache = ResponseCache(Store(":memory:"))
    cache.put("p:m", REQ, DONE.model_copy(update={"finish_reason": "length"}))
    assert cache.get("p:m", REQ) is None
