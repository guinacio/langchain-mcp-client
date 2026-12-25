"""Questions that wait for a person: approvals and what a server asks."""

from __future__ import annotations

import asyncio
import itertools
from collections.abc import Callable, Iterable

from .types import Answer, Ask


class Asks:
    """The open questions of one workspace. Lives on the background loop."""

    def __init__(self, on_change: Callable[[], None]) -> None:
        self._waiting: dict[str, tuple[Ask, asyncio.Future[Answer]]] = {}
        self._numbers = itertools.count(1)
        self._on_change = on_change

    def new_id(self) -> str:
        return f"q{next(self._numbers)}"

    def open(self) -> tuple[Ask, ...]:
        return tuple(ask for ask, _ in list(self._waiting.values()))

    async def ask(self, ask: Ask) -> Answer:
        """Show the question and wait. When the caller is cancelled, the question closes."""
        future: asyncio.Future[Answer] = asyncio.get_running_loop().create_future()
        self._waiting[ask.id] = (ask, future)
        self._on_change()
        try:
            return await future
        finally:
            self._waiting.pop(ask.id, None)
            self._on_change()

    def close(self, ask_ids: Iterable[str]) -> None:
        """Nobody waits for these any more."""
        for ask_id in list(ask_ids):
            self.answer(Answer(ask_id, "cancel"))

    def answer(self, answer: Answer) -> bool:
        """Give the answer. False when the question is closed, or already has one."""
        _, future = self._waiting.get(answer.ask_id, (None, None))
        if future is None or future.done():
            return False
        future.set_result(answer)
        return True
