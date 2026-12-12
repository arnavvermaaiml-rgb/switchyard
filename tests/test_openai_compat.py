"""Fault-injection tests for the HTTP adapter, using respx to fake the network."""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import AsyncIterator
from email.utils import format_datetime

import httpx
import pytest
import respx

from switchyard.providers.base import (
    AuthError,
    BadRequest,
    ChatMessage,
    CompletionRequest,
    MalformedResponse,
    PaymentRequired,
    ProviderError,
    ProviderTimeout,
    ProviderUnavailable,
    RateLimited,
    StreamChunk,
    StreamInterrupted,
)
from switchyard.providers.openai_compat import (
    DEFAULT_RETRY_AFTER_S,
    OpenAICompatProvider,
    estimate_tokens,
    parse_retry_after,
)

BASE = "https://api.example.invalid/v1"
URL = BASE + "/chat/completions"


def ok_body(
    content: object = "hello", finish: object = "stop", usage: object = None
) -> dict[str, object]:
    body: dict[str, object] = {
        "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": finish}]
    }
    body["usage"] = usage if usage is not None else {"prompt_tokens": 7, "completion_tokens": 2}
    return body


REQ = CompletionRequest(
    model="m-1",
    messages=(ChatMessage(role="system", content="sys"), ChatMessage(role="user", content="hi")),
    temperature=0.0,
    max_tokens=32,
    seed=5,
    extra=(("reasoning_effort", "low"),),
)


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient() as c:
        yield c


@pytest.fixture
def provider(client: httpx.AsyncClient) -> OpenAICompatProvider:
    return OpenAICompatProvider(
        "test", BASE + "/", client, api_key="k-123", cost_fn=lambda m, i, o: i * 0.5 + o
    )


@respx.mock
async def test_success_sends_openai_body_and_parses(provider: OpenAICompatProvider) -> None:
    route = respx.post(URL).mock(return_value=httpx.Response(200, json=ok_body()))
    out = await provider.complete(REQ)
    sent = json.loads(route.calls.last.request.content)
    assert sent == {
        "model": "m-1",
        "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
        "temperature": 0.0,
        "max_tokens": 32,
        "seed": 5,
        "reasoning_effort": "low",
    }
    assert route.calls.last.request.headers["authorization"] == "Bearer k-123"
    assert (out.text, out.input_tokens, out.output_tokens) == ("hello", 7, 2)
    assert out.cost_usd == 7 * 0.5 + 2
    assert out.finish_reason == "stop" and not out.usage_estimated
    assert out.latency_ms >= 0


@respx.mock
async def test_no_key_means_no_auth_header(client: httpx.AsyncClient) -> None:
    route = respx.post(URL).mock(return_value=httpx.Response(200, json=ok_body()))
    p = OpenAICompatProvider("local", BASE, client)
    no_seed = REQ.model_copy(update={"seed": None, "extra": ()})
    out = await p.complete(no_seed)
    assert "authorization" not in route.calls.last.request.headers
    assert "seed" not in json.loads(route.calls.last.request.content)
    assert out.cost_usd == 0.0


@pytest.mark.parametrize(
    ("status", "error"),
    [
        (400, BadRequest),
        (401, AuthError),
        (402, PaymentRequired),
        (403, AuthError),
        (404, BadRequest),
        (408, ProviderTimeout),
        (422, BadRequest),
        (429, RateLimited),
        (500, ProviderUnavailable),
        (503, ProviderUnavailable),
        (418, ProviderError),
    ],
)
@respx.mock
async def test_status_codes_map_to_named_errors(
    provider: OpenAICompatProvider, status: int, error: type[Exception]
) -> None:
    respx.post(URL).mock(return_value=httpx.Response(status, text="nope"))
    with pytest.raises(error):
        await provider.complete(REQ)


@respx.mock
async def test_429_carries_retry_after(provider: OpenAICompatProvider) -> None:
    respx.post(URL).mock(return_value=httpx.Response(429, headers={"retry-after": "7"}))
    with pytest.raises(RateLimited) as caught:
        await provider.complete(REQ)
    assert caught.value.retry_after_s == 7.0


@pytest.mark.parametrize(
    "exc", [httpx.ConnectTimeout("t"), httpx.ReadTimeout("t"), httpx.PoolTimeout("t")]
)
@respx.mock
async def test_timeouts(provider: OpenAICompatProvider, exc: Exception) -> None:
    respx.post(URL).mock(side_effect=exc)
    with pytest.raises(ProviderTimeout):
        await provider.complete(REQ)


@pytest.mark.parametrize("exc", [httpx.ConnectError("refused"), httpx.RemoteProtocolError("x")])
@respx.mock
async def test_outages(provider: OpenAICompatProvider, exc: Exception) -> None:
    respx.post(URL).mock(side_effect=exc)
    with pytest.raises(ProviderUnavailable):
        await provider.complete(REQ)


@pytest.mark.parametrize(
    "body",
    [
        "not json at all",
        '{"choices": []}',
        '{"choices": [{"no_message": 1}]}',
        '{"choices": "wrong type"}',
        '{"choices": [{"message": {"content": 42}, "finish_reason": "stop"}]}',
        '{"choices": [{"message": {"content": "trunc',
        "[]",
    ],
)
@respx.mock
async def test_malformed_bodies(provider: OpenAICompatProvider, body: str) -> None:
    respx.post(URL).mock(return_value=httpx.Response(200, text=body))
    with pytest.raises(MalformedResponse):
        await provider.complete(REQ)


@pytest.mark.parametrize(
    ("finish", "expected"), [("length", "length"), (None, "length"), ("stop", "stop")]
)
@respx.mock
async def test_finish_reason(provider: OpenAICompatProvider, finish: object, expected: str) -> None:
    respx.post(URL).mock(return_value=httpx.Response(200, json=ok_body(finish=finish)))
    assert (await provider.complete(REQ)).finish_reason == expected


@respx.mock
async def test_null_content_is_empty_text(provider: OpenAICompatProvider) -> None:
    # Reasoning models can spend all their tokens thinking and return no content.
    respx.post(URL).mock(
        return_value=httpx.Response(200, json=ok_body(content=None, finish="length"))
    )
    out = await provider.complete(REQ)
    assert (out.text, out.finish_reason) == ("", "length")


@pytest.mark.parametrize("usage", [{}, {"prompt_tokens": "7"}, "nonsense"])
@respx.mock
async def test_missing_usage_is_estimated_and_flagged(
    provider: OpenAICompatProvider, usage: object
) -> None:
    body = ok_body(content="abcdefgh")
    body["usage"] = usage
    respx.post(URL).mock(return_value=httpx.Response(200, json=body))
    out = await provider.complete(REQ)
    assert out.usage_estimated
    assert out.output_tokens == estimate_tokens("abcdefgh") == 2


def test_parse_retry_after_formats() -> None:
    assert parse_retry_after("2.5") == 2.5
    assert parse_retry_after("-3") == 0.0
    assert parse_retry_after(None) == DEFAULT_RETRY_AFTER_S
    assert parse_retry_after("soon") == DEFAULT_RETRY_AFTER_S
    now = dt.datetime(2026, 1, 1, tzinfo=dt.UTC)
    later = format_datetime(now + dt.timedelta(seconds=30), usegmt=True)
    assert parse_retry_after(later, now=now.timestamp()) == pytest.approx(30)
    assert parse_retry_after(later) >= 0


@respx.mock
async def test_seed_left_out_when_provider_rejects_it(client: httpx.AsyncClient) -> None:
    # Gemini's compatibility layer answers HTTP 400 to an unknown "seed" field.
    route = respx.post(URL).mock(return_value=httpx.Response(200, json=ok_body()))
    p = OpenAICompatProvider("gemini", BASE, client, send_seed=False)
    await p.complete(REQ)
    assert "seed" not in json.loads(route.calls.last.request.content)


@respx.mock
async def test_429_keeps_the_provider_message(provider: OpenAICompatProvider) -> None:
    respx.post(URL).mock(return_value=httpx.Response(429, text='{"error": "upstream busy"}'))
    with pytest.raises(RateLimited, match="upstream busy"):
        await provider.complete(REQ)


# --- streaming --------------------------------------------------------------


def sse(*events: object, done: bool = True) -> bytes:
    lines = [
        f"{e}\n\n"
        if isinstance(e, str) and e.startswith(":")
        else f"data: {e if isinstance(e, str) else json.dumps(e)}\n\n"
        for e in events
    ]
    if done:
        lines.append("data: [DONE]\n\n")
    return "".join(lines).encode()


def delta(text: str | None = None, finish: str | None = None, role: bool = False) -> object:
    d: dict[str, object] = {}
    if role:
        d["role"] = "assistant"
    if text is not None:
        d["content"] = text
    return {"choices": [{"delta": d, "finish_reason": finish}]}


async def collect(provider: OpenAICompatProvider) -> list[StreamChunk]:
    return [chunk async for chunk in provider.stream(REQ)]


@respx.mock
async def test_stream_reads_sse_and_reports_usage(client: httpx.AsyncClient) -> None:
    route = respx.post(URL).respond(
        200,
        content=sse(
            delta("", role=True),
            ": keep-alive",
            delta("Hel"),
            delta("lo", finish="stop"),
            {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 2}},
        ),
    )
    chunks = await collect(OpenAICompatProvider("p", BASE, client))
    assert [c.text for c in chunks[:-1]] == ["Hel", "lo"]  # the empty role chunk is skipped
    final = chunks[-1].final
    assert final is not None and final.text == "Hello" and final.finish_reason == "stop"
    assert (final.input_tokens, final.output_tokens, final.usage_estimated) == (9, 2, False)
    assert json.loads(route.calls.last.request.content)["stream"] is True


@respx.mock
async def test_stream_reads_groq_usage(client: httpx.AsyncClient) -> None:
    groq_last = {
        "choices": [{"delta": {}, "finish_reason": "stop"}],
        "x_groq": {"usage": {"prompt_tokens": 4, "completion_tokens": 1}},
    }
    respx.post(URL).respond(200, content=sse(delta("ok"), groq_last))
    final = (await collect(OpenAICompatProvider("p", BASE, client)))[-1].final
    assert final is not None and (final.input_tokens, final.output_tokens) == (4, 1)


@respx.mock
async def test_stream_without_usage_estimates_tokens(client: httpx.AsyncClient) -> None:
    respx.post(URL).respond(200, content=sse(delta("abcdefgh", finish="length")))
    final = (await collect(OpenAICompatProvider("p", BASE, client)))[-1].final
    assert final is not None and final.usage_estimated and final.output_tokens == 2
    assert final.finish_reason == "length"


@respx.mock
async def test_stream_cut_off_without_finish_is_interrupted(client: httpx.AsyncClient) -> None:
    respx.post(URL).respond(200, content=sse(delta("half an"), done=False))
    provider = OpenAICompatProvider("p", BASE, client)
    got: list[str] = []
    with pytest.raises(StreamInterrupted, match="without a finish_reason"):
        async for chunk in provider.stream(REQ):
            got.append(chunk.text)
    assert got == ["half an"]


@respx.mock
async def test_stream_bad_json_chunk_is_malformed(client: httpx.AsyncClient) -> None:
    respx.post(URL).respond(200, content=sse(delta("a"), "{not json"))
    with pytest.raises(MalformedResponse, match="bad chunk"):
        await collect(OpenAICompatProvider("p", BASE, client))


@pytest.mark.parametrize(
    "event",
    [[1, 2], {"choices": [None]}, {"choices": [{"delta": {"content": 5}}]}],
    ids=["not-object", "bad-choice", "non-string"],
)
@respx.mock
async def test_stream_odd_chunks_are_malformed(client: httpx.AsyncClient, event: object) -> None:
    respx.post(URL).respond(200, content=sse(event))
    with pytest.raises(MalformedResponse):
        await collect(OpenAICompatProvider("p", BASE, client))


@pytest.mark.parametrize(
    ("status", "error"),
    [(429, RateLimited), (401, AuthError), (503, ProviderUnavailable), (400, BadRequest)],
)
@respx.mock
async def test_stream_error_status_maps_to_named_errors(
    client: httpx.AsyncClient, status: int, error: type[ProviderError]
) -> None:
    respx.post(URL).respond(status, text="nope")
    with pytest.raises(error):
        await collect(OpenAICompatProvider("p", BASE, client))


@respx.mock
async def test_stream_timeout_and_dropped_connection(client: httpx.AsyncClient) -> None:
    provider = OpenAICompatProvider("p", BASE, client)
    respx.post(URL).mock(side_effect=httpx.ReadTimeout("slow"))
    with pytest.raises(ProviderTimeout):
        await collect(provider)
    respx.post(URL).mock(side_effect=httpx.RemoteProtocolError("peer closed"))
    with pytest.raises(StreamInterrupted):
        await collect(provider)
