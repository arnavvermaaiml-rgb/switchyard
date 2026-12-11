"""Retry failed provider calls with exponential backoff and full jitter."""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from switchyard.providers.base import (
    MalformedResponse,
    ProviderTimeout,
    ProviderUnavailable,
    RateLimited,
)

# Failures that may go away on their own. Everything else is raised at once.
RETRYABLE: tuple[type[Exception], ...] = (
    ProviderTimeout,
    RateLimited,
    ProviderUnavailable,
    MalformedResponse,
)


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 4
    base_delay_s: float = 1.0
    max_delay_s: float = 30.0
    multiplier: float = 2.0
    # A Retry-After longer than this usually means a daily quota is spent.
    max_retry_after_s: float = 120.0

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if self.base_delay_s < 0 or self.max_delay_s < 0 or self.multiplier < 1:
            raise ValueError("delays must be non-negative and multiplier at least 1")


def backoff_delay(policy: RetryPolicy, attempt: int, rng: random.Random) -> float:
    """Full jitter: a random wait between 0 and min(max_delay, base * multiplier^(attempt-1))."""
    ceiling = min(policy.max_delay_s, policy.base_delay_s * policy.multiplier ** (attempt - 1))
    return rng.uniform(0, ceiling)


async def call_with_retry[T](
    fn: Callable[[], Awaitable[T]],
    policy: RetryPolicy,
    *,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    rng: random.Random | None = None,
    on_retry: Callable[[Exception], None] | None = None,
) -> tuple[T, int]:
    """Run fn, retrying retryable errors. Returns (result, attempts used).

    on_retry is told about every error that leads to another attempt.
    """
    rng = rng or random.Random()
    for attempt in range(1, policy.max_attempts + 1):
        try:
            return await fn(), attempt
        except RETRYABLE as exc:
            if attempt == policy.max_attempts:
                raise
            delay = backoff_delay(policy, attempt, rng)
            if isinstance(exc, RateLimited):
                if exc.retry_after_s > policy.max_retry_after_s:
                    raise
                delay = max(delay, exc.retry_after_s)
            if on_retry is not None:
                on_retry(exc)
            await sleep(delay)
    raise AssertionError("unreachable")  # pragma: no cover
