"""The gateway over HTTP: OpenAI contract tests, fault injection, races, and the request log.

The official OpenAI Python SDK is the client, so "compatible" means the real SDK
parses our answers, our stream, and our errors. The app runs in-process through
httpx's ASGI transport; no port is opened.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Mapping
from pathlib import Path
from typing import Any, Literal

import httpx
import httpx2
import openai
import pytest
import respx
from openai.types.chat import ChatCompletionMessageParam

from switchyard.calls import GuardedCaller, OpenStream
from switchyard.catalog import Catalog
from switchyard.config import Settings
from switchyard.gateway.app import Gateway, _Log, _sse, create_app, prompt_hash
from switchyard.gateway.fallback import Fallback
from switchyard.gateway.routing import PolicyStore
from switchyard.gateway.schema import ChatRequest
from switchyard.providers.base import ChatMessage, Provider
from switchyard.providers.openai_compat import OpenAICompatProvider
from switchyard.retry import RetryPolicy
from switchyard.store import Store
from tests.fakes import fake_catalog, fake_providers, no_sleep
from tests.test_gateway_routing import entry, write

PAID = Settings(allow_paid_calls=True, spend_cap_usd=1.0)
HELLO: list[ChatCompletionMessageParam] = [{"role": "user", "content": "q"}]


def make_gateway(
    tmp_path: Path,
    providers: Mapping[str, Provider] | None = None,
    *,
    settings: Settings | None = None,
    catalog: Catalog | None = None,
    status: Literal["final", "provisional"] = "provisional",
) -> Gateway:
    catalog = catalog or fake_catalog()
    settings = settings or Settings()
    policy = tmp_path / "policy.json"
    write(policy, entry(task="intent", status=status))  # beta, then gamma, then alpha
    store = Store(tmp_path / "gw.db")
    caller = GuardedCaller(
        catalog,
        providers if providers is not None else fake_providers(),
        store,
        settings,
        retry=RetryPolicy(max_attempts=2),
        sleep=no_sleep,
        today=lambda: "2026-12-13",
    )
    return Gateway(catalog, caller, PolicyStore(policy, catalog), store, settings)


@pytest.fixture
async def http() -> AsyncIterator[Any]:
    """Clients that call the app in-process. The OpenAI SDK ships its own HTTP library
    (httpx2), so the SDK gets an httpx2 client: the contract tests use its real stack."""
    clients: list[httpx2.AsyncClient] = []

    def make(gateway: Gateway) -> httpx2.AsyncClient:
        client = httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=create_app(gateway)), base_url="http://gw"
        )
        clients.append(client)
        return client

    yield make
    for c in clients:
        await c.aclose()


def sdk(client: httpx2.AsyncClient, key: str = "unused") -> openai.AsyncOpenAI:
    return openai.AsyncOpenAI(
        api_key=key, base_url="http://gw/v1", http_client=client, max_retries=0
    )


def log_rows(gateway: Gateway) -> list[dict[str, Any]]:
    return [dict(r) for r in gateway.store.recent_requests(100)][::-1]


# --- OpenAI contract ------------------------------------------------------------


async def test_sdk_parses_a_routed_completion(tmp_path: Path, http: Any) -> None:
    gateway = make_gateway(tmp_path)
    client = sdk(http(gateway))
    raw = await client.chat.completions.with_raw_response.create(
        model="task:intent",
        messages=HELLO,
    )
    resp = raw.parse()
    assert isinstance(resp, openai.types.chat.ChatCompletion)
    assert resp.model == "beta:m" and resp.object == "chat.completion"
    assert resp.id.startswith("chatcmpl-")
    assert resp.choices[0].message.content == "the answer is here"
    assert resp.choices[0].finish_reason == "stop"
    assert resp.usage is not None and resp.usage.total_tokens == 5
    assert raw.headers["x-switchyard-model"] == "beta:m"
    assert raw.headers["x-switchyard-task"] == "intent"
    assert raw.headers["x-switchyard-policy-status"] == "provisional"
    assert raw.headers["x-switchyard-fallbacks"] == "0"


async def test_sdk_reads_a_stream_with_usage(tmp_path: Path, http: Any) -> None:
    client = sdk(http(make_gateway(tmp_path)))
    stream = await client.chat.completions.create(
        model="task:intent",
        messages=HELLO,
        stream=True,
        stream_options={"include_usage": True},
    )
    chunks = [c async for c in stream]
    assert all(isinstance(c, openai.types.chat.ChatCompletionChunk) for c in chunks)
    text = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
    assert text == "the answer is here"
    finishes = [c.choices[0].finish_reason for c in chunks if c.choices]
    assert finishes[-1] == "stop" and finishes.count("stop") == 1
    assert chunks[-1].choices == [] and chunks[-1].usage is not None
    assert chunks[-1].usage.completion_tokens == 4


async def test_stream_without_include_usage_sends_no_usage_chunk(tmp_path: Path, http: Any) -> None:
    client = sdk(http(make_gateway(tmp_path)))
    stream = await client.chat.completions.create(
        model="beta:m",
        messages=HELLO,
        stream=True,
    )
    assert all(c.usage is None and c.choices for c in [c async for c in stream])


async def test_sdk_lists_tasks_and_models(tmp_path: Path, http: Any) -> None:
    page = await sdk(http(make_gateway(tmp_path))).models.list()
    assert [m.id for m in page.data] == ["task:intent", "alpha:m", "beta:m", "gamma:m"]


async def test_text_parts_and_developer_role_are_accepted(tmp_path: Path, http: Any) -> None:
    gateway = make_gateway(tmp_path)
    client = sdk(http(gateway))
    resp = await client.chat.completions.create(
        model="beta:m",
        messages=[
            {"role": "developer", "content": "be brief"},
            {"role": "user", "content": [{"type": "text", "text": "q"}]},
        ],
    )
    assert resp.choices[0].message.content == "the answer is here"
    expected = prompt_hash(
        (ChatMessage(role="system", content="be brief"), ChatMessage(role="user", content="q"))
    )
    assert log_rows(gateway)[-1]["prompt_sha256"] == expected


@pytest.mark.parametrize(
    ("extra", "param"),
    [
        ({"tools": [{"type": "function", "function": {"name": "f"}}]}, "tools"),
        ({"n": 2}, "n"),
        ({"response_format": {"type": "json_object"}}, "response_format"),
        ({"stop": ["\n"]}, "stop"),
        ({"top_p": 0.5}, "top_p"),
        ({"max_tokens": 999_999}, "max_tokens"),
    ],
)
async def test_unsupported_fields_are_refused_by_name(
    tmp_path: Path, http: Any, extra: dict[str, Any], param: str
) -> None:
    client = sdk(http(make_gateway(tmp_path)))
    with pytest.raises(openai.BadRequestError) as err:
        await client.chat.completions.create(
            model="beta:m",
            messages=HELLO,
            **extra,
        )
    assert err.value.status_code == 400
    assert err.value.param == param


async def test_harmless_defaults_are_accepted(tmp_path: Path, http: Any) -> None:
    client = sdk(http(make_gateway(tmp_path)))
    resp = await client.chat.completions.create(
        model="beta:m",
        messages=HELLO,
        top_p=1,
        n=1,
        user="someone",
        response_format={"type": "text"},
    )
    assert resp.choices[0].message.content


async def test_images_and_tool_messages_are_refused(tmp_path: Path, http: Any) -> None:
    client = sdk(http(make_gateway(tmp_path)))
    image: list[ChatCompletionMessageParam] = [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,"}}]}
    ]
    with pytest.raises(openai.BadRequestError, match="only text"):
        await client.chat.completions.create(model="beta:m", messages=image)
    with pytest.raises(openai.BadRequestError, match="tool messages"):
        await client.chat.completions.create(
            model="beta:m",
            messages=[{"role": "tool", "content": "x", "tool_call_id": "1"}],
        )


async def test_malformed_body_is_a_400_in_openai_shape(tmp_path: Path, http: Any) -> None:
    resp = await http(make_gateway(tmp_path)).post(
        "/v1/chat/completions", json={"model": "beta:m", "messages": []}
    )
    assert resp.status_code == 400
    error = resp.json()["error"]
    assert error["type"] == "invalid_request_error" and error["param"] == "messages"


async def test_unknown_model_is_not_found(tmp_path: Path, http: Any) -> None:
    client = sdk(http(make_gateway(tmp_path)))
    with pytest.raises(openai.NotFoundError) as err:
        await client.chat.completions.create(model="gpt-4o", messages=HELLO)
    assert err.value.code == "model_not_found"


async def test_require_final_refuses_a_provisional_task(tmp_path: Path, http: Any) -> None:
    gateway = make_gateway(tmp_path, settings=Settings(gateway_require_final=True))
    with pytest.raises(openai.ConflictError, match="provisional"):
        await sdk(http(gateway)).chat.completions.create(
            model="task:intent",
            messages=HELLO,
        )
    final = make_gateway(
        tmp_path / "f", settings=Settings(gateway_require_final=True), status="final"
    )
    resp = await sdk(http(final)).chat.completions.create(
        model="task:intent",
        messages=HELLO,
    )
    assert resp.model == "beta:m"


async def test_api_key_is_enforced_when_set(tmp_path: Path, http: Any) -> None:
    gateway = make_gateway(tmp_path, settings=Settings(gateway_api_key="s3cret-test-key"))
    client = http(gateway)
    with pytest.raises(openai.AuthenticationError):
        await sdk(client, "wrong").chat.completions.create(
            model="beta:m",
            messages=HELLO,
        )
    with pytest.raises(openai.AuthenticationError):
        await sdk(client, "wrong").models.list()
    ok = await sdk(client, "s3cret-test-key").chat.completions.create(
        model="beta:m",
        messages=HELLO,
    )
    assert ok.choices[0].message.content


async def test_healthz_reports_policy_errors_and_skipped_models(tmp_path: Path, http: Any) -> None:
    gateway = make_gateway(tmp_path)
    gateway.breaker.bench("beta:m", "AuthError: test")
    (tmp_path / "policy.json").write_text("not json")
    body = (await http(gateway).get("/healthz")).json()
    assert body["tasks"] == ["intent"]  # the last good policy is still served
    assert "not valid JSON" in body["policy_error"]
    assert "beta:m" in body["skipped_models"]
    assert body["spent_usd"] == 0.0


# --- fallbacks and faults ---------------------------------------------------------

BETA_URL = "http://beta.invalid/v1/chat/completions"


def with_real_beta(client: httpx.AsyncClient) -> dict[str, Provider]:
    """beta speaks real HTTP (faked by respx); alpha and gamma are mocks."""
    providers: dict[str, Provider] = dict(fake_providers())
    providers["beta"] = OpenAICompatProvider("beta", "http://beta.invalid/v1", client)
    return providers


def sse_body(*texts: str, finish: str | None = "stop") -> bytes:
    events: list[dict[str, Any]] = [
        {"choices": [{"delta": {"content": t}, "finish_reason": None}]} for t in texts
    ]
    if finish is not None:
        events.append({"choices": [{"delta": {}, "finish_reason": finish}]})
    out = "".join(f"data: {json.dumps(e)}\n\n" for e in events)
    return (out + ("data: [DONE]\n\n" if finish else "")).encode()


FAULTS: dict[str, Any] = {
    "timeout": httpx.ReadTimeout("slow"),
    "refused": httpx.ConnectError("connection refused"),
    "429": httpx.Response(429, headers={"retry-after": "1"}, text="slow down"),
    "500": httpx.Response(500, text="oops"),
    "malformed": httpx.Response(200, text="<html>not json</html>"),
}


@pytest.mark.parametrize("fault", sorted(FAULTS))
@respx.mock
async def test_each_fault_falls_back_to_the_next_model(
    tmp_path: Path, http: Any, fault: str
) -> None:
    effect = FAULTS[fault]
    route = respx.post(BETA_URL)
    if isinstance(effect, httpx.Response):
        route.mock(return_value=effect)
    else:
        route.mock(side_effect=effect)
    async with httpx.AsyncClient() as upstream:
        gateway = make_gateway(tmp_path, with_real_beta(upstream))
        raw = await sdk(http(gateway)).chat.completions.with_raw_response.create(
            model="task:intent",
            messages=HELLO,
        )
    assert raw.parse().model == "gamma:m"
    assert raw.headers["x-switchyard-fallbacks"] == "1"
    assert route.call_count == 2  # retried once, then fell back
    tried = json.loads(log_rows(gateway)[-1]["tried_json"])
    assert [(t["model"], t["result"], t["attempts"]) for t in tried] == [
        ("beta:m", "failed", 2),
        ("gamma:m", "ok", 1),
    ]


@respx.mock
async def test_upstream_400_goes_back_to_the_client(tmp_path: Path, http: Any) -> None:
    respx.post(BETA_URL).respond(400, text="context too long")
    async with httpx.AsyncClient() as upstream:
        gateway = make_gateway(tmp_path, with_real_beta(upstream))
        with pytest.raises(openai.BadRequestError, match="context too long") as err:
            await sdk(http(gateway)).chat.completions.create(
                model="task:intent",
                messages=HELLO,
            )
    assert err.value.code == "upstream_rejected"
    assert log_rows(gateway)[-1]["outcome"] == "client_error"


@respx.mock
async def test_stream_falls_back_when_the_first_model_fails_to_start(
    tmp_path: Path, http: Any
) -> None:
    respx.post(BETA_URL).respond(503, text="down")
    async with httpx.AsyncClient() as upstream:
        gateway = make_gateway(tmp_path, with_real_beta(upstream))
        stream = await sdk(http(gateway)).chat.completions.create(
            model="task:intent",
            messages=HELLO,
            stream=True,
        )
        chunks = [c async for c in stream]
    assert {c.model for c in chunks} == {"gamma:m"}
    assert log_rows(gateway)[-1]["outcome"] == "ok"


@respx.mock
async def test_stream_cut_off_part_way_raises_in_the_sdk(tmp_path: Path, http: Any) -> None:
    respx.post(BETA_URL).respond(200, content=sse_body("half of ", "an", finish=None))
    async with httpx.AsyncClient() as upstream:
        gateway = make_gateway(tmp_path, with_real_beta(upstream))
        stream = await sdk(http(gateway)).chat.completions.create(
            model="task:intent",
            messages=HELLO,
            stream=True,
        )
        got: list[str] = []
        with pytest.raises(openai.APIError, match="broke part way"):
            async for chunk in stream:
                got.append(chunk.choices[0].delta.content or "")
    assert "".join(got) == "half of an"  # what arrived is kept; no other model takes over
    row = log_rows(gateway)[-1]
    assert (row["outcome"], row["served_model"]) == ("interrupted", "beta:m")
    assert "StreamInterrupted" in row["error"]


@respx.mock
async def test_real_upstream_stream_is_relayed(tmp_path: Path, http: Any) -> None:
    respx.post(BETA_URL).respond(200, content=sse_body("Hel", "lo"))
    async with httpx.AsyncClient() as upstream:
        gateway = make_gateway(tmp_path, with_real_beta(upstream))
        stream = await sdk(http(gateway)).chat.completions.create(
            model="beta:m",
            messages=HELLO,
            stream=True,
        )
        text = "".join([c.choices[0].delta.content or "" async for c in stream])
    assert text == "Hello"
    assert log_rows(gateway)[-1]["usage_estimated"] == 1


async def test_every_model_down_is_a_503_listing_what_was_tried(tmp_path: Path, http: Any) -> None:
    providers = fake_providers()
    for p in providers.values():
        p.outage = True
    gateway = make_gateway(tmp_path, providers, settings=PAID)
    with pytest.raises(openai.InternalServerError) as err:
        await sdk(http(gateway)).chat.completions.create(
            model="task:intent",
            messages=HELLO,
        )
    assert err.value.status_code == 503 and err.value.code == "all_models_failed"
    assert "beta:m" in str(err.value) and "alpha:m" in str(err.value)
    assert log_rows(gateway)[-1]["outcome"] == "all_failed"


async def test_missing_provider_is_skipped_not_crashed(tmp_path: Path, http: Any) -> None:
    providers: dict[str, Provider] = dict(fake_providers())
    del providers["beta"]  # e.g. no key in .env
    gateway = make_gateway(tmp_path, providers)
    resp = await sdk(http(gateway)).chat.completions.create(
        model="task:intent",
        messages=HELLO,
    )
    assert resp.model == "gamma:m"
    tried = json.loads(log_rows(gateway)[-1]["tried_json"])
    assert tried[0]["result"] == "skipped" and "not set up" in tried[0]["error"]


# --- budget and quota races ---------------------------------------------------------


async def test_budget_race_through_the_gateway(tmp_path: Path, http: Any) -> None:
    # Worst case per call: (1 byte + 16) input + 16 output tokens = 33e-6 USD.
    # The cap fits exactly 3 reservations at once; the rest must be refused.
    settings = Settings(allow_paid_calls=True, spend_cap_usd=100e-6)
    gateway = make_gateway(tmp_path, fake_providers(sleep=True), settings=settings)
    client = http(gateway)
    body = {"model": "alpha:m", "messages": HELLO, "max_tokens": 16}
    responses = await asyncio.gather(
        *(client.post("/v1/chat/completions", json=body) for _ in range(30))
    )
    codes = sorted(r.status_code for r in responses)
    assert codes.count(200) == 3 and codes.count(429) == 27
    assert {r.json()["error"]["code"] for r in responses if r.status_code == 429} == {
        "budget_or_quota"
    }
    spent, reserved = gateway.caller.spend.totals()
    assert reserved == 0.0 and spent <= 100e-6


async def test_quota_race_through_the_gateway(tmp_path: Path, http: Any) -> None:
    gateway = make_gateway(tmp_path, fake_providers(sleep=True), catalog=fake_catalog(per_day=5))
    client = http(gateway)
    body = {"model": "beta:m", "messages": HELLO}
    responses = await asyncio.gather(
        *(client.post("/v1/chat/completions", json=body) for _ in range(12))
    )
    assert sorted(r.status_code for r in responses).count(200) == 5
    assert gateway.caller.quota.used("beta") == 5


async def test_quota_exhaustion_falls_back_on_a_task(tmp_path: Path, http: Any) -> None:
    gateway = make_gateway(tmp_path, catalog=fake_catalog(per_day=1))
    client = sdk(http(gateway))
    first = await client.chat.completions.create(model="task:intent", messages=HELLO)
    second = await client.chat.completions.create(model="task:intent", messages=HELLO)
    assert (first.model, second.model) == ("beta:m", "gamma:m")


# --- request log ------------------------------------------------------------------


async def test_every_request_gets_one_log_row_without_prompt_text(
    tmp_path: Path, http: Any
) -> None:
    gateway = make_gateway(tmp_path)
    client = sdk(http(gateway))
    secret = "my card ends in 4242 and my name is Test Person"
    await client.chat.completions.create(
        model="beta:m", messages=[{"role": "user", "content": secret}]
    )
    with pytest.raises(openai.NotFoundError):
        await client.chat.completions.create(model="nope", messages=HELLO)
    stream = await client.chat.completions.create(
        model="task:intent",
        messages=HELLO,
        stream=True,
    )
    _ = [c async for c in stream]
    rows = log_rows(gateway)
    assert [(r["outcome"], r["status_code"], r["stream"]) for r in rows] == [
        ("ok", 200, 0),
        ("client_error", 404, 0),
        ("ok", 200, 1),
    ]
    assert rows[2]["task"] == "intent" and rows[2]["policy_status"] == "provisional"
    assert rows[2]["output_tokens"] == 4 and rows[1]["output_tokens"] is None
    dump = json.dumps(rows)
    assert "4242" not in dump and "Test Person" not in dump
    assert len(rows[0]["prompt_sha256"]) == 64


async def test_paid_request_logs_list_and_billed_cost(tmp_path: Path, http: Any) -> None:
    gateway = make_gateway(tmp_path, settings=PAID)
    await sdk(http(gateway)).chat.completions.create(
        model="alpha:m",
        messages=HELLO,
    )
    row = log_rows(gateway)[-1]
    assert row["list_usd"] == pytest.approx(5e-6) and row["billed_usd"] == pytest.approx(5e-6)


# --- client hang-ups ----------------------------------------------------------------


async def test_client_leaving_mid_stream_frees_money_and_slot(tmp_path: Path) -> None:
    gateway = make_gateway(tmp_path, settings=PAID, catalog=fake_catalog(concurrency=1))
    fallback = Fallback(gateway.caller, gateway.breaker)
    request = gateway.build_request(
        ChatRequest.model_validate({"model": "alpha:m", "messages": HELLO, "max_tokens": 16}),
        (ChatMessage(role="user", content="q"),),
    )
    served, opened = await fallback.open_stream(("alpha:m",), request)
    log = _Log(gateway, "chatcmpl-test", "alpha:m", True)
    events = _sse(log, fallback, served, opened, include_usage=False)
    await anext(events)  # role chunk
    await anext(events)  # first word
    await events.aclose()  # type: ignore[attr-defined]  # the client went away
    spent, reserved = gateway.caller.spend.totals()
    assert reserved == 0.0 and spent == pytest.approx(33e-6)  # unknown usage: worst case
    row = log_rows(gateway)[-1]
    assert row["outcome"] == "interrupted" and "client disconnected" in row["error"]
    assert gateway.breaker.blocked("alpha:m") is None  # not the model's fault
    # With max_concurrency 1, a new stream can only open if the slot was freed.
    again = await asyncio.wait_for(fallback.open_stream(("alpha:m",), request), timeout=1)
    assert isinstance(again[1], OpenStream)
    await again[1].close()


async def test_close_after_a_full_read_changes_nothing(tmp_path: Path, http: Any) -> None:
    # The response's background task calls close() after every stream; once the
    # stream was read to the end it must not charge or release anything again.
    gateway = make_gateway(tmp_path, settings=PAID)
    stream = await sdk(http(gateway)).chat.completions.create(
        model="alpha:m",
        messages=HELLO,
        stream=True,
    )
    _ = [c async for c in stream]
    spent, reserved = gateway.caller.spend.totals()
    assert spent == pytest.approx(5e-6) and reserved == 0.0


async def test_a_full_rate_limit_window_falls_back_instead_of_waiting(
    tmp_path: Path, http: Any
) -> None:
    catalog = fake_catalog()
    providers = {
        **catalog.providers,
        "beta": catalog.providers["beta"].model_copy(update={"requests_per_minute": 1}),
    }
    gateway = make_gateway(tmp_path, catalog=catalog.model_copy(update={"providers": providers}))
    gateway.caller.max_slot_wait_s = 5.0
    client = sdk(http(gateway))
    first = await client.chat.completions.create(model="task:intent", messages=HELLO)
    second = await asyncio.wait_for(
        client.chat.completions.create(model="task:intent", messages=HELLO), timeout=2
    )
    assert (first.model, second.model) == ("beta:m", "gamma:m")
    tried = json.loads(log_rows(gateway)[-1]["tried_json"])
    assert tried[0]["result"] == "skipped" and "SlotUnavailable" in tried[0]["error"]
