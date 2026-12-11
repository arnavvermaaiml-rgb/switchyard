from __future__ import annotations

import asyncio
import hashlib
import time

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from switchyard.providers import (
    ChatMessage,
    CompletionRequest,
    MalformedResponse,
    MockModelSpec,
    MockProvider,
    Provider,
    ProviderTimeout,
    ProviderUnavailable,
    RateLimited,
)
from switchyard.providers.mock import unit_draw

CHEAP = MockModelSpec(name="cheap", accuracy=0.7, input_usd_per_mtok=0.1, output_usd_per_mtok=0.2)
STRONG = MockModelSpec(
    name="strong", accuracy=0.95, input_usd_per_mtok=3.0, output_usd_per_mtok=15.0
)


def req(
    prompt: str, model: str = "cheap", seed: int | None = None, **kw: object
) -> CompletionRequest:
    return CompletionRequest.model_validate(
        {"model": model, "messages": [{"role": "user", "content": prompt}], "seed": seed, **kw}
    )


def provider(**kw: object) -> MockProvider:
    return MockProvider([CHEAP, STRONG], **kw)  # type: ignore[arg-type]


def test_mock_satisfies_provider_protocol() -> None:
    p: Provider = provider()
    assert p.name == "mock"


async def test_same_request_gives_identical_completion() -> None:
    p = provider(answer_key={"q": "a"})
    first = await p.complete(req("q"))
    second = await p.complete(req("q"))
    assert first == second


async def test_seed_changes_the_draw_but_stays_reproducible() -> None:
    prompts = [f"q{i}" for i in range(200)]
    p = provider(answer_key={q: "a" for q in prompts})
    run_a = [(await p.complete(req(q, seed=1))).text for q in prompts]
    run_b = [(await p.complete(req(q, seed=2))).text for q in prompts]
    run_a_again = [(await p.complete(req(q, seed=1))).text for q in prompts]
    assert run_a == run_a_again
    assert run_a != run_b


@given(prompt=st.text(min_size=1), seed=st.none() | st.integers())
async def test_accuracy_one_is_always_right(prompt: str, seed: int | None) -> None:
    p = MockProvider([MockModelSpec(name="m", accuracy=1.0)], answer_key={prompt: "gold"})
    assert (await p.complete(req(prompt, model="m", seed=seed))).text == "gold"


@given(prompt=st.text(min_size=1), seed=st.none() | st.integers())
async def test_accuracy_zero_is_always_wrong(prompt: str, seed: int | None) -> None:
    p = MockProvider([MockModelSpec(name="m", accuracy=0.0)], answer_key={prompt: "gold"})
    assert (await p.complete(req(prompt, model="m", seed=seed))).text != "gold"


async def test_wrong_answer_never_collides_with_gold() -> None:
    # Make the gold label equal to the wrong answer the mock would produce.
    tag = hashlib.sha256(b"m|None|q").hexdigest()[:8]
    p = MockProvider([MockModelSpec(name="m", accuracy=0.0)], answer_key={"q": f"wrong-{tag}"})
    assert (await p.complete(req("q", model="m"))).text != f"wrong-{tag}"


async def test_observed_accuracy_matches_spec() -> None:
    # 2000 Bernoulli draws at p=0.7 have sd ~0.010; 0.05 is a 5-sigma band.
    # The hash makes this fully deterministic, so it cannot flake.
    prompts = [f"item-{i}" for i in range(2000)]
    p = provider(answer_key={q: "gold" for q in prompts})
    hits = [(await p.complete(req(q))).text == "gold" for q in prompts]
    assert abs(sum(hits) / len(hits) - CHEAP.accuracy) < 0.05


async def test_unknown_prompt_gets_a_stable_placeholder() -> None:
    p = provider()
    out = await p.complete(req("not in key"))
    assert out.text.startswith("mock answer ")
    assert out == await p.complete(req("not in key"))


async def test_cost_uses_per_million_token_prices() -> None:
    p = provider(answer_key={"one two three": "four five"})
    p_strong = MockProvider(
        [MockModelSpec(name="m", accuracy=1.0, input_usd_per_mtok=3.0, output_usd_per_mtok=15.0)],
        answer_key={"one two three": "four five"},
    )
    out = await p_strong.complete(req("one two three", model="m"))
    assert (out.input_tokens, out.output_tokens) == (3, 2)
    assert out.cost_usd == pytest.approx((3 * 3.0 + 2 * 15.0) / 1_000_000)
    assert (await p.complete(req("one two three"))).cost_usd >= 0


@given(
    words_in=st.integers(min_value=1, max_value=50),
    in_price=st.floats(min_value=0, max_value=100),
    out_price=st.floats(min_value=0, max_value=100),
)
@settings(max_examples=50)
async def test_cost_is_never_negative(words_in: int, in_price: float, out_price: float) -> None:
    spec = MockModelSpec(
        name="m", accuracy=0.5, input_usd_per_mtok=in_price, output_usd_per_mtok=out_price
    )
    out = await MockProvider([spec]).complete(req(" ".join(["w"] * words_in), model="m"))
    assert out.cost_usd >= 0
    assert out.input_tokens == words_in


async def test_latency_stays_within_base_plus_jitter() -> None:
    p = provider()
    for i in range(100):
        out = await p.complete(req(f"p{i}"))
        assert CHEAP.base_latency_ms <= out.latency_ms < CHEAP.base_latency_ms + CHEAP.jitter_ms


async def test_sleep_mode_actually_waits() -> None:
    spec = MockModelSpec(name="m", accuracy=1.0, base_latency_ms=30, jitter_ms=0)
    p = MockProvider([spec], sleep=True)
    start = time.perf_counter()
    await p.complete(req("x", model="m"))
    assert time.perf_counter() - start >= 0.025


async def test_max_tokens_truncates_and_reports_length() -> None:
    p = provider(answer_key={"q": "a b c d e"})
    p_sure = MockProvider([MockModelSpec(name="m", accuracy=1.0)], answer_key={"q": "a b c d e"})
    out = await p_sure.complete(req("q", model="m", max_tokens=2))
    assert (out.text, out.finish_reason) == ("a b", "length")
    assert (await p.complete(req("q", max_tokens=100))).finish_reason == "stop"


@pytest.mark.parametrize(
    ("fault", "error"),
    [
        ("timeout", ProviderTimeout),
        ("rate_limit", RateLimited),
        ("outage", ProviderUnavailable),
        ("malformed", MalformedResponse),
    ],
)
async def test_scheduled_fault_hits_only_its_call(fault: str, error: type[Exception]) -> None:
    p = provider(faults={2: fault})
    await p.complete(req("a"))
    with pytest.raises(error):
        await p.complete(req("a"))
    await p.complete(req("a"))
    assert p.calls == 3


async def test_rate_limit_carries_retry_after() -> None:
    p = provider(faults={1: "rate_limit"})
    with pytest.raises(RateLimited) as caught:
        await p.complete(req("a"))
    assert caught.value.retry_after_s == 1.0


async def test_truncated_fault_cuts_text() -> None:
    p = MockProvider(
        [MockModelSpec(name="m", accuracy=1.0)],
        answer_key={"q": "the full answer"},
        faults={1: "truncated"},
    )
    out = await p.complete(req("q", model="m"))
    assert out.finish_reason == "length"
    assert out.text == "the full answer"[: len("the full answer") // 2]


async def test_outage_flag_fails_every_call_until_cleared() -> None:
    p = provider(outage=True)
    for _ in range(3):
        with pytest.raises(ProviderUnavailable):
            await p.complete(req("a"))
    p.outage = False
    assert (await p.complete(req("a"))).text


async def test_unknown_model_is_a_caller_bug() -> None:
    with pytest.raises(ValueError, match="unknown mock model"):
        await provider().complete(req("a", model="nope"))


async def test_concurrent_calls_get_unique_call_numbers() -> None:
    p = provider(faults={7: "timeout"})
    results = await asyncio.gather(
        *(p.complete(req(f"p{i}")) for i in range(20)), return_exceptions=True
    )
    assert p.calls == 20
    assert sum(isinstance(r, ProviderTimeout) for r in results) == 1


def test_prompt_is_last_user_message() -> None:
    r = CompletionRequest(
        model="m",
        messages=(
            ChatMessage(role="system", content="sys"),
            ChatMessage(role="user", content="first"),
            ChatMessage(role="assistant", content="reply"),
            ChatMessage(role="user", content="second"),
        ),
    )
    assert r.prompt == "second"
    no_user = CompletionRequest(model="m", messages=(ChatMessage(role="system", content="s"),))
    assert no_user.prompt == ""


@pytest.mark.parametrize(
    "bad",
    [
        {"model": "", "messages": [{"role": "user", "content": "x"}]},
        {"model": "m", "messages": []},
        {"model": "m", "messages": [{"role": "user", "content": "x"}], "temperature": 3},
        {"model": "m", "messages": [{"role": "user", "content": "x"}], "max_tokens": 0},
        {"model": "m", "messages": [{"role": "robot", "content": "x"}]},
    ],
)
def test_invalid_requests_are_rejected(bad: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        CompletionRequest.model_validate(bad)


@pytest.mark.parametrize("accuracy", [-0.1, 1.1])
def test_accuracy_must_be_a_probability(accuracy: float) -> None:
    with pytest.raises(ValidationError):
        MockModelSpec(name="m", accuracy=accuracy)


@given(parts=st.lists(st.text() | st.integers() | st.none(), max_size=5))
def test_unit_draw_is_in_unit_interval(parts: list[object]) -> None:
    u = unit_draw(*parts)
    assert 0.0 <= u < 1.0
    assert u == unit_draw(*parts)
