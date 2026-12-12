"""The OpenAI-compatible HTTP app.

POST /v1/chat/completions  route by `model`, fall back on failure, log the request
GET  /v1/models            tasks from the routing policy, then catalog models
GET  /healthz              policy reload errors, skipped models, spend so far
"""

from __future__ import annotations

import hashlib
import hmac
import json
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.background import BackgroundTask

from switchyard import __version__
from switchyard.calls import GuardedCaller, OpenStream
from switchyard.catalog import Catalog
from switchyard.config import Settings
from switchyard.gateway.fallback import (
    AllModelsFailed,
    CircuitBreaker,
    ClientRequestError,
    Fallback,
    Tried,
)
from switchyard.gateway.routing import PolicyStore, Route, RouteError
from switchyard.gateway.schema import (
    ChatRequest,
    UnsupportedRequest,
    chunk_body,
    completion_body,
    error_body,
    new_id,
)
from switchyard.providers.base import ChatMessage, Completion, CompletionRequest, ProviderError
from switchyard.store import RequestRow, Store

DEFAULT_MAX_TOKENS = 1024
# Used when the client sends no temperature. The harness measures quality at 0,
# so the routing evidence only speaks for answers made the same way.
DEFAULT_TEMPERATURE = 0.0


def prompt_hash(messages: tuple[ChatMessage, ...]) -> str:
    """A hash of the messages, so repeats can be counted without keeping any text."""
    digest = hashlib.sha256()
    for m in messages:
        for part in (m.role, m.content):
            data = part.encode("utf-8")
            digest.update(len(data).to_bytes(8, "big") + data)
    return digest.hexdigest()


@dataclass
class Gateway:
    catalog: Catalog
    caller: GuardedCaller
    policies: PolicyStore
    store: Store
    settings: Settings
    breaker: CircuitBreaker = field(default_factory=CircuitBreaker)

    def build_request(self, chat: ChatRequest, messages: tuple[ChatMessage, ...]) -> Any:
        max_tokens = chat.output_limit(
            min(DEFAULT_MAX_TOKENS, self.settings.gateway_max_tokens),
            self.settings.gateway_max_tokens,
        )
        temperature = DEFAULT_TEMPERATURE if chat.temperature is None else chat.temperature

        def build(name: str) -> CompletionRequest:
            model = self.catalog.model(name)
            return CompletionRequest(
                model=model.model_id,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                seed=chat.seed,
                extra=tuple(sorted(model.extra.items())),
            )

        return build


@dataclass
class _Log:
    """Collects what one request did, then writes exactly one log row."""

    gateway: Gateway
    request_id: str
    requested: str
    stream: bool
    started: float = field(default_factory=time.perf_counter)
    route: Route | None = None
    prompt_sha256: str = ""

    def write(
        self,
        status: int,
        outcome: str,
        *,
        served: str | None = None,
        tried: list[Tried] | None = None,
        completion: Completion | None = None,
        billed: float = 0.0,
        error: str | None = None,
    ) -> None:
        list_usd = None
        if served is not None and completion is not None:
            list_usd = self.gateway.catalog.model(served).list_cost(
                completion.input_tokens, completion.output_tokens
            )
        self.gateway.store.log_request(
            RequestRow(
                request_id=self.request_id,
                task=None if self.route is None else self.route.task,
                requested_model=self.requested,
                served_model=served,
                status_code=status,
                outcome=outcome,
                policy_status=None if self.route is None else self.route.policy_status,
                stream=self.stream,
                tried_json=json.dumps([t.as_json() for t in tried or []]),
                input_tokens=None if completion is None else completion.input_tokens,
                output_tokens=None if completion is None else completion.output_tokens,
                usage_estimated=None if completion is None else completion.usage_estimated,
                list_usd=list_usd,
                billed_usd=billed,
                latency_ms=(time.perf_counter() - self.started) * 1000,
                upstream_ms=None if completion is None else completion.latency_ms,
                prompt_sha256=self.prompt_sha256,
                error=error,
            )
        )


def _error(
    status: int, message: str, kind: str, code: str | None = None, param: str | None = None
) -> JSONResponse:
    return JSONResponse(error_body(message, kind, code, param), status_code=status)


def _headers(log: _Log, served: str, tried: list[Tried]) -> dict[str, str]:
    route = log.route
    headers = {
        "x-request-id": log.request_id,
        "x-switchyard-model": served,
        "x-switchyard-fallbacks": str(sum(1 for t in tried if t.result != "ok")),
    }
    if route is not None and route.task is not None:
        headers["x-switchyard-task"] = route.task
        headers["x-switchyard-policy-status"] = route.policy_status or ""
    return headers


def _all_failed_response(exc: AllModelsFailed) -> JSONResponse:
    if exc.only_refusals:
        return _error(429, str(exc), "insufficient_quota", "budget_or_quota")
    return _error(503, str(exc), "server_error", "all_models_failed")


def create_app(gateway: Gateway) -> FastAPI:
    app = FastAPI(title="SwitchYard gateway", version=__version__)
    key = gateway.settings.gateway_api_key

    def authorized(request: Request) -> bool:
        if key is None:
            return True
        sent = request.headers.get("authorization", "")
        expected = f"Bearer {key.get_secret_value()}"
        return hmac.compare_digest(sent.encode(), expected.encode())

    @app.exception_handler(RequestValidationError)
    async def _invalid(_: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(p) for p in first.get("loc", ()) if p != "body") or None
        return _error(
            400,
            f"invalid request: {first.get('msg', 'bad body')}",
            "invalid_request_error",
            "invalid_value",
            loc,
        )

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        gateway.policies.refresh()
        spent, reserved = gateway.caller.spend.totals()
        return {
            "status": "ok",
            "version": __version__,
            "tasks": sorted(gateway.policies.policy.tasks),
            "policy_error": gateway.policies.last_error,
            "skipped_models": gateway.breaker.state(),
            "spent_usd": spent,
            "reserved_usd": reserved,
        }

    @app.get("/v1/models", response_model=None)
    async def models(request: Request) -> Response | dict[str, Any]:
        if not authorized(request):
            return _error(
                401, "missing or wrong API key", "invalid_request_error", "invalid_api_key"
            )
        data = [
            {"id": name, "object": "model", "created": 0, "owned_by": "switchyard"}
            for name in gateway.policies.model_names()
        ]
        return {"object": "list", "data": data}

    @app.post("/v1/chat/completions", response_model=None)
    async def chat_completions(request: Request, chat: ChatRequest) -> Response:
        if not authorized(request):
            return _error(
                401, "missing or wrong API key", "invalid_request_error", "invalid_api_key"
            )
        log = _Log(gateway, new_id(), chat.model, chat.stream)
        try:
            chat.check_supported()
            messages = chat.chat_messages()
            log.prompt_sha256 = prompt_hash(messages)
            build = gateway.build_request(chat, messages)
            log.route = gateway.policies.route(
                chat.model, require_final=gateway.settings.gateway_require_final
            )
        except UnsupportedRequest as exc:
            log.write(400, "client_error", error=str(exc))
            return _error(400, str(exc), "invalid_request_error", "unsupported", exc.param)
        except RouteError as exc:
            log.write(exc.status, "client_error", error=str(exc))
            return _error(exc.status, str(exc), "invalid_request_error", exc.code, "model")

        fallback = Fallback(gateway.caller, gateway.breaker)
        try:
            if chat.stream:
                served, opened = await fallback.open_stream(log.route.models, build)
            else:
                served, outcome = await fallback.complete(log.route.models, build)
        except ClientRequestError as exc:
            log.write(400, "client_error", tried=exc.tried, error=str(exc))
            return _error(400, str(exc), "invalid_request_error", "upstream_rejected")
        except AllModelsFailed as exc:
            response = _all_failed_response(exc)
            outcome_name = "refused" if exc.only_refusals else "all_failed"
            log.write(response.status_code, outcome_name, tried=exc.tried, error=str(exc))
            return response

        headers = _headers(log, served, fallback.tried)
        if chat.stream:
            include_usage = chat.stream_options is not None and chat.stream_options.include_usage
            return StreamingResponse(
                _sse(log, fallback, served, opened, include_usage),
                media_type="text/event-stream",
                headers={**headers, "cache-control": "no-cache"},
                # If the client leaves before the body starts, the generator never
                # runs; this still settles the money and frees the slot. A no-op otherwise.
                background=BackgroundTask(opened.close),
            )
        assert outcome.completion is not None
        log.write(
            200,
            "ok",
            served=served,
            tried=fallback.tried,
            completion=outcome.completion,
            billed=outcome.billed_usd,
        )
        return JSONResponse(
            completion_body(log.request_id, served, outcome.completion), headers=headers
        )

    return app


def _event(body: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(body)}\n\n".encode()


async def _sse(
    log: _Log, fallback: Fallback, served: str, opened: OpenStream, include_usage: bool
) -> AsyncIterator[bytes]:
    """Relay the stream as OpenAI chunks. A failure part way sends an error event, no [DONE]."""
    rid = log.request_id
    error: ProviderError | None = None
    chunks = aiter(opened)
    try:
        yield _event(chunk_body(rid, served, role=True, text=""))
        async for chunk in chunks:
            if chunk.text:
                yield _event(chunk_body(rid, served, text=chunk.text))
            if chunk.final is not None:
                yield _event(chunk_body(rid, served, finish=chunk.final.finish_reason))
                if include_usage:
                    yield _event(chunk_body(rid, served, usage_of=chunk.final, no_choices=True))
        yield b"data: [DONE]\n\n"
    except ProviderError as exc:
        error = exc
        message = f"the stream from {served} broke part way: {type(exc).__name__}: {exc}"
        yield _event(error_body(message, "server_error", "stream_interrupted"))
    finally:
        # Runs on success, on a broken stream, and when the client hangs up. Closing
        # the inner stream settles the money and frees the rate-limit slot; the
        # settling happens before its first await, so it survives cancellation.
        pending: BaseException | None = None
        try:
            await chunks.aclose()  # type: ignore[attr-defined]
        except BaseException as exc:
            pending = exc
        finished = error is not None or opened.completion is not None
        if finished:  # a client hanging up says nothing about the model's health
            fallback.stream_finished(served, error)
        if error is not None:
            detail: str | None = f"{type(error).__name__}: {error}"
        elif opened.completion is None:
            detail = "client disconnected before the end"
        else:
            detail = None
        log.write(
            200,
            "ok" if detail is None else "interrupted",
            served=served,
            tried=fallback.tried,
            completion=opened.completion,
            billed=opened.billed_usd,
            error=detail,
        )
        if pending is not None:
            raise pending
