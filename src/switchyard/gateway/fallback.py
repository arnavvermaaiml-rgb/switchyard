"""Try models in order until one answers, and stop calling models that keep failing."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial

from switchyard.calls import CallOutcome, GuardedCaller, OpenStream
from switchyard.guards import GuardError
from switchyard.providers.base import (
    AuthError,
    BadRequest,
    CompletionRequest,
    PaymentRequired,
    ProviderError,
)

FAILURE_THRESHOLD = 3
COOLDOWN_S = 60.0
BENCH_S = 3600.0  # a wrong key or a payment demand will not fix itself in a minute


@dataclass
class _ModelHealth:
    failures: int = 0  # in a row
    blocked_until: float = 0.0
    reason: str = ""


class CircuitBreaker:
    """Skip a model after repeated failures instead of paying for each one.

    After FAILURE_THRESHOLD failures in a row the model is skipped for
    COOLDOWN_S seconds. Once that passes, the next request tries it again: a
    success resets the count, a failure skips it for another cooldown at once.
    """

    def __init__(
        self,
        threshold: int = FAILURE_THRESHOLD,
        cooldown_s: float = COOLDOWN_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.threshold = threshold
        self.cooldown_s = cooldown_s
        self._clock = clock
        self._health: dict[str, _ModelHealth] = {}

    def blocked(self, model: str) -> str | None:
        health = self._health.get(model)
        if health is None or self._clock() >= health.blocked_until:
            return None
        left = health.blocked_until - self._clock()
        return f"{model} is skipped for {left:.0f}s more: {health.reason}"

    def success(self, model: str) -> None:
        self._health.pop(model, None)

    def failure(self, model: str, reason: str) -> None:
        health = self._health.setdefault(model, _ModelHealth())
        health.failures += 1
        if health.failures >= self.threshold:
            health.blocked_until = self._clock() + self.cooldown_s
            health.reason = f"{health.failures} failures in a row, last: {reason}"

    def bench(self, model: str, reason: str, seconds: float = BENCH_S) -> None:
        health = self._health.setdefault(model, _ModelHealth())
        health.blocked_until = self._clock() + seconds
        health.reason = reason

    def state(self) -> dict[str, str]:
        """Models currently skipped, with why. For /healthz."""
        return {m: r for m in self._health if (r := self.blocked(m)) is not None}


@dataclass(frozen=True)
class Tried:
    """One model the gateway considered for a request."""

    model: str
    result: str  # "ok", "failed", "skipped" (a guard refused), "client_error"
    error: str | None = None
    attempts: int = 0

    def as_json(self) -> dict[str, object]:
        return {
            "model": self.model,
            "result": self.result,
            "error": self.error,
            "attempts": self.attempts,
        }


class ClientRequestError(Exception):
    """A provider said the request itself is wrong (HTTP 400). Not retried elsewhere."""

    def __init__(self, error: BadRequest, tried: list[Tried]) -> None:
        super().__init__(str(error))
        self.tried = tried


class AllModelsFailed(Exception):
    def __init__(self, tried: list[Tried]) -> None:
        self.tried = tried
        # Only guard refusals: nothing was even sent, we are out of budget or quota.
        self.only_refusals = all(t.result == "skipped" for t in tried)
        summary = "; ".join(f"{t.model}: {t.error}" for t in tried)
        super().__init__(f"every model failed ({summary})")


def _describe(error: Exception) -> str:
    return f"{type(error).__name__}: {error}"


@dataclass
class Fallback:
    """The fallback loop, shared by normal and streaming requests."""

    caller: GuardedCaller
    breaker: CircuitBreaker
    tried: list[Tried] = field(default_factory=list)

    def _failed(self, model: str, error: ProviderError, attempts: int) -> None:
        """Record a provider failure. Raises ClientRequestError for a 400."""
        if isinstance(error, BadRequest):
            self.tried.append(Tried(model, "client_error", _describe(error), attempts))
            raise ClientRequestError(error, self.tried)
        if isinstance(error, (AuthError, PaymentRequired)):
            self.breaker.bench(model, _describe(error))
        else:
            self.breaker.failure(model, _describe(error))
        self.tried.append(Tried(model, "failed", _describe(error), attempts))

    async def complete(
        self, models: tuple[str, ...], build: Callable[[str], CompletionRequest]
    ) -> tuple[str, CallOutcome]:
        for model in models:
            try:
                outcome = await self.caller.call(
                    model, build(model), stop=partial(self.breaker.blocked, model)
                )
            except GuardError as exc:
                self.tried.append(Tried(model, "skipped", _describe(exc)))
                continue
            if outcome.error is not None:
                self._failed(model, outcome.error, outcome.attempts)
                continue
            self.breaker.success(model)
            self.tried.append(Tried(model, "ok", None, outcome.attempts))
            return model, outcome
        raise AllModelsFailed(self.tried)

    async def open_stream(
        self, models: tuple[str, ...], build: Callable[[str], CompletionRequest]
    ) -> tuple[str, OpenStream]:
        """Like complete(), but only until the first chunk: after that there is no going back."""
        for model in models:
            try:
                opened = await self.caller.open_stream(
                    model, build(model), stop=partial(self.breaker.blocked, model)
                )
            except GuardError as exc:
                self.tried.append(Tried(model, "skipped", _describe(exc)))
                continue
            if isinstance(opened, CallOutcome):
                assert opened.error is not None
                self._failed(model, opened.error, opened.attempts)
                continue
            self.tried.append(Tried(model, "ok", None, opened.attempts))
            return model, opened
        raise AllModelsFailed(self.tried)

    def stream_finished(self, model: str, error: Exception | None) -> None:
        """Tell the breaker how a stream that had started ended."""
        if error is None:
            self.breaker.success(model)
        else:
            self.breaker.failure(model, _describe(error))
            last = self.tried[-1]
            self.tried[-1] = Tried(model, "failed", _describe(error), last.attempts)
