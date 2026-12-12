"""Client-side rate limiting: stay under a provider's limits instead of hitting them."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from switchyard.guards import GuardError

WINDOW_S = 60.0


class SlotUnavailable(GuardError):
    """No rate-limit slot within the allowed wait. Nothing was sent."""


class RateLimiter:
    """At most `max_concurrency` calls in flight and `per_minute` starts per rolling minute."""

    def __init__(
        self,
        max_concurrency: int,
        per_minute: int,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if max_concurrency < 1 or per_minute < 1:
            raise ValueError("limits must be at least 1")
        self._slots = asyncio.Semaphore(max_concurrency)
        self._per_minute = per_minute
        self._starts: deque[float] = deque()
        self._lock = asyncio.Lock()
        self._clock = clock
        self._sleep = sleep

    async def _wait_for_window(self, deadline: float | None) -> None:
        # One waiter at a time, so callers are released in arrival order.
        async with self._lock:
            while True:
                now = self._clock()
                while self._starts and self._starts[0] <= now - WINDOW_S:
                    self._starts.popleft()
                if len(self._starts) < self._per_minute:
                    self._starts.append(now)
                    return
                wait = self._starts[0] + WINDOW_S - now
                if deadline is not None and now + wait > deadline:
                    raise SlotUnavailable(
                        f"the next free slot is {wait:.0f}s away "
                        f"({self._per_minute} requests per minute)"
                    )
                await self._sleep(wait)

    @asynccontextmanager
    async def slot(self, max_wait_s: float | None = None) -> AsyncIterator[None]:
        """Hold one slot. With max_wait_s, refuse instead of waiting longer than that.

        The batch runner waits as long as it takes. The gateway passes a limit,
        because a client should get a fallback or a quick error, not a minute's wait.
        """
        deadline = None if max_wait_s is None else self._clock() + max_wait_s
        if max_wait_s is None:
            await self._slots.acquire()
        else:
            try:
                await asyncio.wait_for(self._slots.acquire(), timeout=max_wait_s)
            except TimeoutError as exc:
                raise SlotUnavailable(f"all slots stayed busy for {max_wait_s:.0f}s") from exc
        try:
            await self._wait_for_window(deadline)
            yield
        finally:
            self._slots.release()
