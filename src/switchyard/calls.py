"""One guarded model call, shared by the harness runner and the gateway.

Every call goes through the same steps:
1. reserve the worst-case cost (refused if paid calls are off or the cap would be passed),
2. wait for a rate-limit slot and take one unit of the provider's daily quota,
3. retry failures that may go away on their own,
4. swap the reservation for the real cost.

Guard refusals (spend, quota, a halted model) are raised as GuardError before
anything is sent. Provider failures come back inside CallOutcome, so callers
decide what a failure means: the runner saves an error row, the gateway falls
back to the next model.
"""

from __future__ import annotations

import asyncio
import dataclasses
import random
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import AsyncExitStack
from dataclasses import dataclass

from switchyard.catalog import Catalog, ModelConfig
from switchyard.config import Settings
from switchyard.guards import GuardError, QuotaGuard, SpendGuard, worst_case_cost
from switchyard.providers.base import (
    Completion,
    CompletionRequest,
    Provider,
    ProviderError,
    StreamChunk,
    StreamingProvider,
    StreamInterrupted,
)
from switchyard.ratelimit import RateLimiter
from switchyard.retry import RetryPolicy, call_with_retry
from switchyard.store import Store

DEFAULT_RETRY = RetryPolicy()
# Asked before each attempt: a reason to stop calling this model, or None.
StopCheck = Callable[[], str | None]


class ModelHalted(GuardError):
    """This model was stopped earlier; do not call it again."""


class ProviderNotConfigured(GuardError):
    """No provider object for this model, usually because its API key is not set."""


@dataclass(frozen=True)
class CallOutcome:
    """What one guarded call produced. Exactly one of completion and error is set."""

    completion: Completion | None
    error: ProviderError | None
    attempts: int
    billed_usd: float
    retried: tuple[str, ...]  # error types that led to another attempt


def billed_cost(model: ModelConfig, completion: Completion) -> float:
    """What the call really costs: nothing on a free tier, the list price otherwise."""
    if model.free:
        return 0.0
    return model.list_cost(completion.input_tokens, completion.output_tokens) or 0.0


class GuardedCaller:
    def __init__(
        self,
        catalog: Catalog,
        providers: Mapping[str, Provider],
        store: Store,
        settings: Settings,
        *,
        retry: RetryPolicy = DEFAULT_RETRY,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rng: random.Random | None = None,
        today: Callable[[], str] | None = None,
        limiters: Mapping[str, RateLimiter] | None = None,
        max_slot_wait_s: float | None = None,
    ) -> None:
        self.catalog = catalog
        # None: wait for a rate-limit slot as long as it takes (the batch runner).
        self.max_slot_wait_s = max_slot_wait_s
        self.providers = providers
        self.spend = SpendGuard(store, settings)
        self.quota = QuotaGuard(store, catalog, today)
        self.retry = retry
        self.sleep = sleep
        self.rng = rng or random.Random(0)
        self.limiters = dict(limiters or {})

    def retry_policy(self, provider: str) -> RetryPolicy:
        """The default retry policy, with the provider's own attempt limit if it sets one."""
        limit = self.catalog.providers[provider].max_attempts
        return self.retry if limit is None else dataclasses.replace(self.retry, max_attempts=limit)

    def limiter(self, provider: str) -> RateLimiter:
        if provider not in self.limiters:
            cfg = self.catalog.providers[provider]
            self.limiters[provider] = RateLimiter(cfg.max_concurrency, cfg.requests_per_minute)
        return self.limiters[provider]

    def _provider(self, model: ModelConfig) -> Provider:
        provider = self.providers.get(model.provider)
        if provider is None:
            raise ProviderNotConfigured(
                f"{model.name}: provider {model.provider!r} is not set up (is its key in .env?)"
            )
        return provider

    def _reserve(self, model: ModelConfig, request: CompletionRequest) -> float:
        return self.spend.reserve(
            model, worst_case_cost(model, request.messages, request.max_tokens)
        )

    async def call(
        self, name: str, request: CompletionRequest, *, stop: StopCheck | None = None
    ) -> CallOutcome:
        """Make one guarded call to the named catalog model. Raises GuardError if refused."""
        model = self.catalog.model(name)
        provider = self._provider(model)
        limiter = self.limiter(model.provider)
        reserved = self._reserve(model, request)
        attempts = 0
        retried: list[str] = []

        async def attempt() -> Completion:
            nonlocal attempts
            async with limiter.slot(self.max_slot_wait_s):
                if stop is not None and (reason := stop()) is not None:
                    raise ModelHalted(reason)
                self.quota.take(model.provider)
                attempts += 1
                return await provider.complete(request)

        try:
            completion, _ = await call_with_retry(
                attempt,
                self.retry_policy(model.provider),
                sleep=self.sleep,
                rng=self.rng,
                on_retry=lambda exc: retried.append(type(exc).__name__),
            )
        except ProviderError as exc:
            self.spend.settle(reserved, 0.0)
            return CallOutcome(None, exc, attempts, 0.0, tuple(retried))
        except BaseException:
            # Guard refusals, cancellation, bugs: release the money, then re-raise.
            self.spend.settle(reserved, 0.0)
            raise

        billed = billed_cost(model, completion)
        self.spend.settle(reserved, billed)
        return CallOutcome(completion, None, attempts, billed, tuple(retried))

    async def open_stream(
        self, name: str, request: CompletionRequest, *, stop: StopCheck | None = None
    ) -> OpenStream | CallOutcome:
        """Start a guarded stream and wait for its first piece of text.

        Retries (and the gateway's fallbacks) are only possible up to this point:
        once text has reached the client, another model cannot take over.
        Returns an OpenStream on success, or a CallOutcome holding the error.
        Raises GuardError if a guard refuses.
        """
        model = self.catalog.model(name)
        provider = self._provider(model)
        if not isinstance(provider, StreamingProvider):
            raise TypeError(f"provider {model.provider!r} cannot stream")
        limiter = self.limiter(model.provider)
        reserved = self._reserve(model, request)
        attempts = 0
        retried: list[str] = []

        async def attempt() -> tuple[AsyncExitStack, AsyncIterator[StreamChunk], StreamChunk]:
            nonlocal attempts
            stack = AsyncExitStack()
            try:
                # The rate-limit slot stays held until the whole stream is done.
                await stack.enter_async_context(limiter.slot(self.max_slot_wait_s))
                if stop is not None and (reason := stop()) is not None:
                    raise ModelHalted(reason)
                self.quota.take(model.provider)
                attempts += 1
                chunks = provider.stream(request)
                stack.push_async_callback(_aclose, chunks)
                try:
                    first = await anext(chunks)
                except StopAsyncIteration as exc:
                    raise StreamInterrupted(f"{name}: stream ended before any text") from exc
                return stack, chunks, first
            except BaseException:
                await stack.aclose()
                raise

        try:
            (stack, chunks, first), _ = await call_with_retry(
                attempt,
                self.retry_policy(model.provider),
                sleep=self.sleep,
                rng=self.rng,
                on_retry=lambda exc: retried.append(type(exc).__name__),
            )
        except ProviderError as exc:
            self.spend.settle(reserved, 0.0)
            return CallOutcome(None, exc, attempts, 0.0, tuple(retried))
        except BaseException:
            self.spend.settle(reserved, 0.0)
            raise
        return OpenStream(self, model, reserved, stack, chunks, first, attempts, tuple(retried))


async def _aclose(chunks: AsyncIterator[StreamChunk]) -> None:
    aclose = getattr(chunks, "aclose", None)
    if aclose is not None:
        await aclose()


class OpenStream:
    """A stream that has produced its first text. Iterate it once to get every chunk.

    The cost reservation is settled when iteration ends. If the stream breaks or
    the client goes away part way, the real usage is unknown, so a paid model is
    charged its full worst-case reservation rather than a guess.
    """

    def __init__(
        self,
        caller: GuardedCaller,
        model: ModelConfig,
        reserved: float,
        stack: AsyncExitStack,
        chunks: AsyncIterator[StreamChunk],
        first: StreamChunk,
        attempts: int,
        retried: tuple[str, ...],
    ) -> None:
        self._caller = caller
        self._model = model
        self._reserved = reserved
        self._stack = stack
        self._chunks = chunks
        self.first = first
        self.attempts = attempts
        self.retried = retried
        self.completion: Completion | None = None  # set when the stream finishes cleanly
        self.billed_usd = 0.0
        self._done = False

    async def __aiter__(self) -> AsyncIterator[StreamChunk]:
        if self._done:
            raise RuntimeError("an OpenStream can only be read once")
        self._done = True
        try:
            yield self.first
            if self.first.final is not None:
                self.completion = self.first.final
            else:
                async for chunk in self._chunks:
                    yield chunk
                    if chunk.final is not None:
                        self.completion = chunk.final
                        break
                if self.completion is None:
                    raise StreamInterrupted(f"{self._model.name}: stream ended without a finish")
        finally:
            if self.completion is not None:
                self.billed_usd = billed_cost(self._model, self.completion)
            else:
                self.billed_usd = self._reserved  # unknown usage: charge the worst case
            self._caller.spend.settle(self._reserved, self.billed_usd)
            await self._stack.aclose()

    async def close(self) -> None:
        """Give the stream up without reading it (releases the slot, charges worst case)."""
        if not self._done:
            self._done = True
            self.billed_usd = self._reserved
            self._caller.spend.settle(self._reserved, self.billed_usd)
            await self._stack.aclose()
