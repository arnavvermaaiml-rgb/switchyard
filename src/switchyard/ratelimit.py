"""Client-side rate limiting: stay under a provider's limits instead of hitting them."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

WINDOW_S = 60.0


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

    async def _wait_for_window(self) -> None:
        # One waiter at a time, so callers are released in arrival order.
        async with self._lock:
            while True:
                now = self._clock()
                while self._starts and self._starts[0] <= now - WINDOW_S:
                    self._starts.popleft()
                if len(self._starts) < self._per_minute:
                    self._starts.append(now)
                    return
                await self._sleep(self._starts[0] + WINDOW_S - now)

    @asynccontextmanager
    async def slot(self) -> AsyncIterator[None]:
        async with self._slots:
            await self._wait_for_window()
            yield
