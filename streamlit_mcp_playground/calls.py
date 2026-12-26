"""One tool call in progress: its state, its progress reports, and what its answer means. No Streamlit here."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Any

from mcp import types as mcp

from . import convert
from .clock import Clock
from .types import ToolCall, ToolInfo

PROGRESS_PAUSE = 0.2  # seconds between two reports that the page shows
# A check can take up to its limit. Here it does not stop the loop that all sessions share.
_checks = ThreadPoolExecutor(2, "schema-check")

Update = Callable[[ToolCall], None]


@dataclass
class Running:
    """A call in progress. The clock stops while the server waits for an answer from the person."""

    call: ToolCall
    clock: Clock = field(default_factory=Clock)
    turn_clock: Clock | None = None
    asks: set[str] = field(default_factory=set)  # questions that close together with the call
    update: Update = lambda _: None  # gets every state of the call
    sent: float | None = None  # when the last request `tools/call` went out. None while a question is open.
    over: bool = False  # nobody waits for the result any more

    def change(self, **changes: Any) -> None:
        self.call = replace(self.call, **changes)
        self.update(self.call)


class Progress:
    """The reports of a server. It can send thousands of them, and the page gets the newest one now and then."""

    def __init__(self, running: Running) -> None:
        self._running, self._shown, self._last = running, 0.0, ""
        self._later: asyncio.TimerHandle | None = None

    async def report(self, done: float, total: float | None, message: str | None) -> None:
        share = f"{done / total:.0%}" if total else f"{done:g}"
        self._last = f"{share} {(message or '')[:200]}".strip()
        if self._later is None:
            wait = max(0.0, self._shown + PROGRESS_PAUSE - time.monotonic())
            self._later = asyncio.get_running_loop().call_later(wait, self._show)

    def _show(self) -> None:
        self._shown, self._later = time.monotonic(), None
        if self._running.call.status == "running":
            self._running.change(progress=self._last)

    def close(self) -> None:
        if self._later:
            self._later.cancel()


async def outcome(result: mcp.CallToolResult, tool: ToolInfo | None) -> dict[str, Any]:
    """What the answer changes in the `ToolCall`. The result is checked against the output schema of the tool."""
    content = convert.blocks(result.content)
    if result.is_error:
        text = "\n".join(b.text for b in content if b.kind == "text") or "The tool reported an error without text."
        return {"status": "error", "error": text, "content": content, "structured": result.structured_content}
    found: dict[str, Any] = {"status": "done", "content": content, "structured": result.structured_content}
    if tool and tool.output_schema:
        work = _checks.submit(convert.schema_errors, result.structured_content, tool.output_schema)
        errors = await asyncio.wrap_future(work)
        found |= {"schema_ok": None if errors is None else not errors, "schema_error": "\n".join(errors or [])}
    return found
