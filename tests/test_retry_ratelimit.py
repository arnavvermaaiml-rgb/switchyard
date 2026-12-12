from __future__ import annotations

import asyncio
import random

import pytest
from hypothesis import given
from hypothesis import strategies as st

from switchyard.providers.base import (
    AuthError,
    BadRequest,
    MalformedResponse,
    PaymentRequired,
    ProviderTimeout,
    ProviderUnavailable,
    RateLimited,
)
from switchyard.ratelimit import RateLimiter, SlotUnavailable
from switchyard.retry import RetryPolicy, backoff_delay, call_with_retry


class FakeSleep:
    def __init__(self) -> None:
        self.waits: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.waits.append(seconds)


def failing(errors: list[Exception], result: str = "ok"):  # type: ignore[no-untyped-def]
    calls = {"n": 0}

    async def fn() -> str:
        calls["n"] += 1
        if errors:
            raise errors.pop(0)
        return result

    return fn, calls


@pytest.mark.parametrize(
    "error",
    [ProviderTimeout("t"), RateLimited(1.0), ProviderUnavailable("u"), MalformedResponse("m")],
)
async def test_retryable_errors_are_retried(error: Exception) -> None:
    fn, calls = failing([error, error])
    sleep = FakeSleep()
    result, attempts = await call_with_retry(fn, RetryPolicy(), sleep=sleep, rng=random.Random(0))
    assert (result, attempts, calls["n"]) == ("ok", 3, 3)
    assert len(sleep.waits) == 2


@pytest.mark.parametrize("error", [AuthError("a"), BadRequest("b"), PaymentRequired("p")])
async def test_permanent_errors_are_never_retried(error: Exception) -> None:
    fn, calls = failing([error])
    sleep = FakeSleep()
    with pytest.raises(type(error)):
        await call_with_retry(fn, RetryPolicy(), sleep=sleep)
    assert calls["n"] == 1 and sleep.waits == []


async def test_gives_up_after_max_attempts() -> None:
    fn, calls = failing([ProviderTimeout("t")] * 10)
    with pytest.raises(ProviderTimeout):
        await call_with_retry(fn, RetryPolicy(max_attempts=3), sleep=FakeSleep())
    assert calls["n"] == 3


async def test_rate_limit_waits_at_least_retry_after() -> None:
    fn, _ = failing([RateLimited(9.0)])
    sleep = FakeSleep()
    await call_with_retry(fn, RetryPolicy(base_delay_s=0.1), sleep=sleep, rng=random.Random(1))
    assert sleep.waits[0] >= 9.0


async def test_very_long_retry_after_means_quota_spent() -> None:
    fn, calls = failing([RateLimited(3600.0)])
    with pytest.raises(RateLimited):
        await call_with_retry(fn, RetryPolicy(max_retry_after_s=120), sleep=FakeSleep())
    assert calls["n"] == 1


@given(
    attempt=st.integers(min_value=1, max_value=30),
    base=st.floats(min_value=0, max_value=10),
    cap=st.floats(min_value=0, max_value=60),
    seed=st.integers(),
)
def test_backoff_never_exceeds_the_cap(attempt: int, base: float, cap: float, seed: int) -> None:
    policy = RetryPolicy(base_delay_s=base, max_delay_s=cap)
    delay = backoff_delay(policy, attempt, random.Random(seed))
    assert 0 <= delay <= min(cap, base * 2 ** (attempt - 1)) + 1e-9


@pytest.mark.parametrize("kwargs", [{"max_attempts": 0}, {"base_delay_s": -1}, {"multiplier": 0.5}])
def test_bad_policies_are_rejected(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        RetryPolicy(**kwargs)  # type: ignore[arg-type]


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.now += seconds
        await asyncio.sleep(0)


async def test_rate_limiter_spreads_starts_over_the_window() -> None:
    clock = FakeClock()
    limiter = RateLimiter(max_concurrency=10, per_minute=3, clock=clock, sleep=clock.sleep)
    starts: list[float] = []

    async def call() -> None:
        async with limiter.slot():
            starts.append(clock.now)

    await asyncio.gather(*(call() for _ in range(7)))
    assert starts[:3] == [0.0, 0.0, 0.0]
    assert starts[3:6] == [60.0, 60.0, 60.0]
    assert starts[6] == 120.0
    # No 60-second window ever holds more than 3 starts.
    for t in starts:
        assert sum(1 for s in starts if t <= s < t + 60) <= 3


async def test_rate_limiter_caps_concurrency() -> None:
    limiter = RateLimiter(max_concurrency=2, per_minute=1000)
    active = peak = 0

    async def call() -> None:
        nonlocal active, peak
        async with limiter.slot():
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.01)
            active -= 1

    await asyncio.gather(*(call() for _ in range(10)))
    assert peak == 2


def test_rate_limiter_rejects_zero_limits() -> None:
    with pytest.raises(ValueError):
        RateLimiter(0, 10)


async def test_on_retry_hears_every_retried_error() -> None:
    fn, _ = failing([ProviderTimeout("t"), RateLimited(0.1)])
    heard: list[str] = []
    await call_with_retry(
        fn, RetryPolicy(), sleep=FakeSleep(), on_retry=lambda e: heard.append(type(e).__name__)
    )
    assert heard == ["ProviderTimeout", "RateLimited"]


async def test_bounded_wait_refuses_when_the_window_is_full() -> None:
    clock = FakeClock()
    limiter = RateLimiter(max_concurrency=10, per_minute=2, clock=clock, sleep=clock.sleep)
    for _ in range(2):
        async with limiter.slot(max_wait_s=5):
            pass
    with pytest.raises(SlotUnavailable, match="60s away"):
        async with limiter.slot(max_wait_s=5):
            pass
    assert clock.now == 0.0  # refused at once, without sleeping
    clock.now = 56.0  # the next start is 4s away: within the limit, so it waits
    async with limiter.slot(max_wait_s=5):
        assert clock.now == 60.0


async def test_bounded_wait_refuses_when_every_slot_stays_busy() -> None:
    limiter = RateLimiter(max_concurrency=1, per_minute=1000)
    release = asyncio.Event()

    async def hold() -> None:
        async with limiter.slot():
            await release.wait()

    holder = asyncio.create_task(hold())
    await asyncio.sleep(0)
    with pytest.raises(SlotUnavailable, match="busy"):
        async with limiter.slot(max_wait_s=0.05):
            pass
    release.set()
    await holder
    async with limiter.slot(max_wait_s=0.05):  # the slot was not leaked
        pass
