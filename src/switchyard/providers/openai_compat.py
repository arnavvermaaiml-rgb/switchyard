"""One HTTP adapter for every provider that speaks the OpenAI chat-completions format.

Groq, OpenRouter, Gemini (through its OpenAI compatibility layer) and Ollama all
accept the same request body at `<base_url>/chat/completions`. This class sends
that request and turns every failure into one of the named errors in base.py,
so the retry code can decide what to do without looking at HTTP details.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import AsyncIterator, Callable
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from switchyard.providers.base import (
    AuthError,
    BadRequest,
    Completion,
    CompletionRequest,
    FinishReason,
    MalformedResponse,
    PaymentRequired,
    ProviderError,
    ProviderTimeout,
    ProviderUnavailable,
    RateLimited,
    StreamChunk,
    StreamInterrupted,
)

DEFAULT_RETRY_AFTER_S = 2.0
# Cost of one call in USD, given (model_id, input_tokens, output_tokens).
CostFn = Callable[[str, int, int], float]


def parse_retry_after(value: str | None, now: float | None = None) -> float:
    """Read a Retry-After header: either seconds ("2.5") or an HTTP date."""
    if not value:
        return DEFAULT_RETRY_AFTER_S
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value).timestamp()
    except (TypeError, ValueError):
        return DEFAULT_RETRY_AFTER_S
    return max(0.0, when - (time.time() if now is None else now))


def estimate_tokens(text: str) -> int:
    """Rough fallback when a provider omits usage: about 4 characters per token."""
    return math.ceil(len(text) / 4)


def _error_for_status(response: httpx.Response) -> ProviderError:
    status = response.status_code
    detail = f"HTTP {status}: {response.text[:200]}"
    if status == 429:
        return RateLimited(parse_retry_after(response.headers.get("retry-after")), detail)
    if status in (401, 403):
        return AuthError(detail)
    if status == 402:
        return PaymentRequired(detail)
    if status == 408:
        return ProviderTimeout(detail)
    if status in (400, 404, 422):
        return BadRequest(detail)
    if status >= 500:
        return ProviderUnavailable(detail)
    return ProviderError(detail)


class OpenAICompatProvider:
    """A Provider backed by an OpenAI-compatible HTTP endpoint."""

    def __init__(
        self,
        name: str,
        base_url: str,
        client: httpx.AsyncClient,
        *,
        api_key: str | None = None,
        cost_fn: CostFn | None = None,
        timeout_s: float = 60.0,
        send_seed: bool = True,
    ) -> None:
        self.name = name
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._client = client
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._cost_fn = cost_fn
        self._timeout = timeout_s
        # Gemini's compatibility layer rejects "seed" with HTTP 400.
        self._send_seed = send_seed

    def _body(self, request: CompletionRequest) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": request.model,
            "messages": [m.model_dump() for m in request.messages],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }
        if request.seed is not None and self._send_seed:
            body["seed"] = request.seed
        body.update(dict(request.extra))
        return body

    async def complete(self, request: CompletionRequest) -> Completion:
        start = time.perf_counter()
        try:
            response = await self._client.post(
                self._url, json=self._body(request), headers=self._headers, timeout=self._timeout
            )
        except httpx.TimeoutException as exc:
            raise ProviderTimeout(f"{self.name}: {type(exc).__name__}") from exc
        except httpx.TransportError as exc:
            raise ProviderUnavailable(f"{self.name}: {type(exc).__name__}") from exc
        latency_ms = (time.perf_counter() - start) * 1000

        if response.status_code != 200:
            raise _error_for_status(response)
        return self._parse(request, response, latency_ms)

    def _parse(
        self, request: CompletionRequest, response: httpx.Response, latency_ms: float
    ) -> Completion:
        try:
            data = response.json()
            choice = data["choices"][0]
            text = choice["message"].get("content") or ""
            raw_finish = choice.get("finish_reason")
        except (json.JSONDecodeError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise MalformedResponse(f"{self.name}: {response.text[:200]!r}") from exc
        if not isinstance(text, str):
            raise MalformedResponse(f"{self.name}: content is not a string")
        # A body cut off mid-stream usually has no finish_reason at all.
        finish: FinishReason = "stop" if raw_finish == "stop" else "length"

        usage = data.get("usage") if isinstance(data, dict) else None
        return self._completion(request, text, finish, usage, latency_ms)

    def _completion(
        self,
        request: CompletionRequest,
        text: str,
        finish: FinishReason,
        usage: object,
        latency_ms: float,
    ) -> Completion:
        estimated = not (
            isinstance(usage, dict)
            and isinstance(usage.get("prompt_tokens"), int)
            and isinstance(usage.get("completion_tokens"), int)
        )
        if estimated:
            input_tokens = sum(estimate_tokens(m.content) for m in request.messages)
            output_tokens = estimate_tokens(text)
        else:
            assert isinstance(usage, dict)
            input_tokens, output_tokens = usage["prompt_tokens"], usage["completion_tokens"]

        cost = self._cost_fn(request.model, input_tokens, output_tokens) if self._cost_fn else 0.0
        return Completion(
            model=request.model,
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost,
            latency_ms=latency_ms,
            finish_reason=finish,
            usage_estimated=estimated,
        )

    async def stream(self, request: CompletionRequest) -> AsyncIterator[StreamChunk]:
        """Stream the answer. Yields text chunks, then one chunk with the full Completion.

        The body is read as server-sent events: lines of `data: {json}`, ending
        with `data: [DONE]`. Chunks with no text (the first one often only names
        the role) are skipped. Usage is read from whichever chunk carries it;
        Groq puts it under `x_groq`. Without it, tokens are estimated.
        """
        body = {**self._body(request), "stream": True}
        start = time.perf_counter()
        parts: list[str] = []
        finish: FinishReason | None = None
        usage: object = None
        try:
            async with self._client.stream(
                "POST", self._url, json=body, headers=self._headers, timeout=self._timeout
            ) as response:
                if response.status_code != 200:
                    await response.aread()
                    raise _error_for_status(response)
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue  # blank separators and ": keep-alive" comments
                    payload = line[len("data:") :].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        data = json.loads(payload)
                    except json.JSONDecodeError as exc:
                        bad = payload[:200]
                        raise MalformedResponse(f"{self.name}: bad chunk {bad!r}") from exc
                    if not isinstance(data, dict):
                        raise MalformedResponse(f"{self.name}: chunk is not an object")
                    usage = _chunk_usage(data) or usage
                    text, reason = _chunk_delta(self.name, data)
                    if reason is not None:
                        finish = "stop" if reason == "stop" else "length"
                    if text:
                        parts.append(text)
                        yield StreamChunk(text=text)
        except httpx.TimeoutException as exc:
            raise ProviderTimeout(f"{self.name}: {type(exc).__name__}") from exc
        except httpx.TransportError as exc:
            raise StreamInterrupted(f"{self.name}: {type(exc).__name__}") from exc
        if finish is None:
            raise StreamInterrupted(f"{self.name}: stream ended without a finish_reason")
        latency_ms = (time.perf_counter() - start) * 1000
        yield StreamChunk(
            final=self._completion(request, "".join(parts), finish, usage, latency_ms)
        )


def _chunk_usage(data: dict[str, Any]) -> object:
    usage = data.get("usage")
    if usage:
        return usage
    groq = data.get("x_groq")
    return groq.get("usage") if isinstance(groq, dict) else None


def _chunk_delta(name: str, data: dict[str, Any]) -> tuple[str, str | None]:
    """The text and finish_reason in one stream chunk. A usage-only chunk has no choices."""
    choices = data.get("choices")
    if not choices:
        return "", None
    try:
        choice = choices[0]
        text = (choice.get("delta") or {}).get("content") or ""
        reason = choice.get("finish_reason")
    except (AttributeError, IndexError, KeyError, TypeError) as exc:
        raise MalformedResponse(f"{name}: chunk without a usable choice") from exc
    if not isinstance(text, str):
        raise MalformedResponse(f"{name}: delta content is not a string")
    return text, reason if isinstance(reason, str) else None
