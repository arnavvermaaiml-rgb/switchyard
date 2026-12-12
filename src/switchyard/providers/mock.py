"""A deterministic, offline provider for tests.

Each fake model has an accuracy. For a prompt found in the answer key, the mock
hashes (model, seed, prompt) to a number u in [0, 1) and answers correctly when
u < accuracy. Same inputs give the same output every time. A different seed
gives a different, but still reproducible, draw.

Faults can be scheduled by call number to test retries and fallbacks.
Token counts are word counts, which is close enough for cost arithmetic in tests.
"""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import AsyncIterator, Iterable, Mapping
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from switchyard.providers.base import (
    Completion,
    CompletionRequest,
    FinishReason,
    MalformedResponse,
    ProviderTimeout,
    ProviderUnavailable,
    RateLimited,
    StreamChunk,
    StreamInterrupted,
)

Fault = Literal["timeout", "rate_limit", "outage", "malformed", "truncated"]


class MockModelSpec(BaseModel):
    """How one fake model behaves."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(min_length=1)
    accuracy: float = Field(ge=0.0, le=1.0)
    input_usd_per_mtok: float = Field(default=0.0, ge=0.0)
    output_usd_per_mtok: float = Field(default=0.0, ge=0.0)
    base_latency_ms: float = Field(default=100.0, ge=0.0)
    jitter_ms: float = Field(default=50.0, ge=0.0)


def unit_draw(*parts: object) -> float:
    """Hash the parts to a float in [0, 1). Stable across runs and machines."""
    digest = hashlib.sha256("\x1f".join(map(str, parts)).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def count_tokens(text: str) -> int:
    return len(text.split())


class MockProvider:
    name = "mock"

    def __init__(
        self,
        models: Iterable[MockModelSpec],
        answer_key: Mapping[str, str] | None = None,
        faults: Mapping[int, Fault] | None = None,
        *,
        outage: bool = False,
        sleep: bool = False,
    ) -> None:
        self._models = {spec.name: spec for spec in models}
        self._answer_key = dict(answer_key or {})
        self._faults = dict(faults or {})
        self.outage = outage
        self._sleep = sleep
        self.calls = 0

    async def complete(self, request: CompletionRequest) -> Completion:
        completion, _ = await self._respond(request, streaming=False)
        return completion

    async def stream(self, request: CompletionRequest) -> AsyncIterator[StreamChunk]:
        """Send the same answer as complete(), one word per chunk.

        The "truncated" fault sends half the words and then breaks the stream,
        which is what a dropped connection looks like to the gateway.
        """
        completion, fault = await self._respond(request, streaming=True)
        words = completion.text.split(" ")
        cut = len(words) // 2 if fault == "truncated" else len(words)
        for i, word in enumerate(words[: max(cut, 1)]):
            yield StreamChunk(text=word if i == 0 else " " + word)
        if fault == "truncated":
            raise StreamInterrupted(f"{request.model}: stream dropped part way")
        yield StreamChunk(final=completion)

    async def _respond(
        self, request: CompletionRequest, *, streaming: bool
    ) -> tuple[Completion, Fault | None]:
        # Count before any await so concurrent calls each get a unique number.
        self.calls += 1
        call_number = self.calls

        spec = self._models.get(request.model)
        if spec is None:
            raise ValueError(f"unknown mock model {request.model!r}")
        fault = self._faults.get(call_number)
        if self.outage or fault == "outage":
            raise ProviderUnavailable(f"{request.model} is down")
        if fault == "timeout":
            raise ProviderTimeout(f"{request.model} timed out")
        if fault == "rate_limit":
            raise RateLimited(retry_after_s=1.0)
        if fault == "malformed":
            raise MalformedResponse(f"{request.model} returned an unparseable body")

        prompt = request.prompt
        text = self._answer(spec, prompt, request.seed)
        latency_ms = spec.base_latency_ms + spec.jitter_ms * unit_draw(
            "latency", spec.name, request.seed, prompt
        )
        if self._sleep:
            await asyncio.sleep(latency_ms / 1000)

        finish: FinishReason = "stop"
        words = text.split()
        if len(words) > request.max_tokens:
            text, finish = " ".join(words[: request.max_tokens]), "length"
        if fault == "truncated" and not streaming:
            text, finish = text[: len(text) // 2], "length"

        input_tokens = sum(count_tokens(m.content) for m in request.messages)
        output_tokens = count_tokens(text)
        cost = (
            input_tokens * spec.input_usd_per_mtok + output_tokens * spec.output_usd_per_mtok
        ) / 1_000_000
        completion = Completion(
            model=spec.name,
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost,
            latency_ms=latency_ms,
            finish_reason=finish,
        )
        return completion, fault

    def _answer(self, spec: MockModelSpec, prompt: str, seed: int | None) -> str:
        tag = hashlib.sha256(f"{spec.name}|{seed}|{prompt}".encode()).hexdigest()[:8]
        expected = self._answer_key.get(prompt)
        if expected is None:
            return f"mock answer {tag}"
        if unit_draw("answer", spec.name, seed, prompt) < spec.accuracy:
            return expected
        wrong = f"wrong-{tag}"
        return wrong if wrong != expected else wrong + "-x"
