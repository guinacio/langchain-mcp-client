"""One background thread with one asyncio loop. Everything that must outlive a page run happens here."""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Coroutine
from concurrent.futures import Future
from typing import Any, TypeVar

T = TypeVar("T")
log = logging.getLogger(__name__)


class Loop:
    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, name="mcp-playground", daemon=True)
        self._thread.start()

    def submit(self, work: Coroutine[Any, Any, T]) -> Future[T]:
        """Start `work` and return at once."""
        future = asyncio.run_coroutine_threadsafe(work, self._loop)
        future.add_done_callback(_report)
        return future

    def call(self, work: Coroutine[Any, Any, T], timeout: float = 10) -> T:
        """Run `work` and wait. Only for work that does not wait for a server or a person."""
        return self.submit(work).result(timeout)

    def stop(self) -> None:
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(5)


def _report(future: Future[Any]) -> None:
    if not future.cancelled() and (error := future.exception()):
        # The type only. The text of an error can contain a key or data from a server.
        log.error("Background work failed: %s", type(error).__name__)
