"""Time that stops while a person is thinking."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Coroutine, Iterator
from contextlib import contextmanager
from typing import Any, TypeVar

T = TypeVar("T")


class Clock:
    """Counts time, except while a question is open. Used for durations and for limits."""

    def __init__(self) -> None:
        self._start = time.monotonic()
        self._paused_for = 0.0
        self._paused_at: float | None = None
        self._open = 0
        self._running = asyncio.Event()
        self._running.set()

    @property
    def seconds(self) -> float:
        now = self._paused_at if self._paused_at is not None else time.monotonic()
        return now - self._start - self._paused_for

    @property
    def ms(self) -> int:
        return round(self.seconds * 1000)

    @contextmanager
    def paused(self) -> Iterator[None]:
        self._open += 1
        if self._open == 1:
            self._paused_at = time.monotonic()
            self._running.clear()
        try:
            yield
        finally:
            self._open -= 1
            if self._open == 0 and self._paused_at is not None:
                self._paused_for += time.monotonic() - self._paused_at
                self._paused_at = None
                self._running.set()

    async def reaches(self, limit: float) -> None:
        """Return when `limit` seconds have been counted."""
        while (left := limit - self.seconds) > 0:
            await self._running.wait()
            await asyncio.sleep(min(left, 1.0))

    async def run(self, work: Coroutine[Any, Any, T], limit: float) -> T:
        """Run `work`, and cancel it with a TimeoutError when the clock reaches `limit`."""
        task = asyncio.ensure_future(work)
        timer = asyncio.create_task(self.reaches(limit))
        try:
            await asyncio.wait({task, timer}, return_when=asyncio.FIRST_COMPLETED)
            if task.done():
                return task.result()
            raise TimeoutError
        finally:
            timer.cancel()
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
