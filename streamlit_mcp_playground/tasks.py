"""Tool calls that a server runs as a task (the MCP Tasks extension, SEP-2663).

The server answers `tools/call` with an ID. This app then asks for the state again and again, until the task ends.
No Streamlit here. See docs/v3/plan.md, section 6, and docs/v3/reference/tasks.md.

Nothing here trusts the server: IDs, messages, times, questions and results are checked, cut or limited.
"""

from __future__ import annotations

import asyncio
import contextlib
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from fastmcp import Client
from mcp import MCPError, Method
from mcp import types as mcp
from mcp.client.extension import ClaimContext, ClientExtension, ResultClaim
from mcp.client.session import ClientRequestContext
from mcp_types.version import MODERN_PROTOCOL_VERSIONS
from pydantic import ConfigDict, ValidationError

from .calls import Running
from .security import Refused, visible
from .types import TaskInfo, TaskStep

EXTENSION = "io.modelcontextprotocol/tasks"
TASK_LIMIT = 1800.0  # seconds, or the `ttlMs` of the task when that is shorter
PAUSE, MIN_PAUSE, MAX_PAUSE = 2.0, 0.5, 60.0  # seconds between two looks. The server suggests a value.
REQUEST_LIMIT = 30.0
STOP_LIMIT = 10.0  # seconds that the app waits for the server to say that the task has stopped
CREATED_WITHIN = 1.0  # seconds in which a server is expected to answer with a task, or not
MISSES, OUTAGE = 3, 30.0  # looks in a row that fail, and seconds since the first of them, before the app gives up
MAX_QUESTIONS = 20  # of one task
MAX_ID = 1000
SAID = 300  # characters of a status message
WHY = 2000  # characters of an error
MAX_STEPS = 50  # the newest ones, for the page

STATUSES = {"working", "input_required", "completed", "failed", "cancelled"}
ENDED = {"completed", "failed", "cancelled"}
# The request itself is wrong, such as an ID that the server does not know. To send it again does not help.
FINAL_ERRORS = {mcp.INVALID_PARAMS, mcp.METHOD_NOT_FOUND, mcp.MISSING_REQUIRED_CLIENT_CAPABILITY}

STOPPING = "The app asked the server to stop the task."
STOPPED = "The server has stopped the task."
TOO_LATE = "The task ended on the server before it could be stopped."
NOT_SURE = "The server did not confirm that the task has stopped. It may still be running there."


# What goes over the wire --------------------------------------------------------------------------------------


class _Any(mcp.Result):
    """Any object. `read` checks the fields."""

    model_config = ConfigDict(extra="allow")


class _Created(_Any):
    result_type: Literal["task"]


class _Params(mcp.RequestParams):
    task_id: str
    input_responses: dict[str, Any] | None = None


class Started(mcp.CallToolResult):
    """Stands in for the result that does not exist yet."""

    raw: dict[str, Any]


class TasksClientExtension(ClientExtension):
    """Says that this app knows tasks, and hands over the first answer of one.

    FastMCP has one too. It follows a task inside the call and shows nothing until the end. It adds itself to every
    client as soon as something imports `fastmcp_tasks`, but not to a client that brings its own, as this app does.
    """

    identifier = EXTENSION

    def claims(self) -> Sequence[ResultClaim[Any]]:
        async def hand_over(created: _Created, _: ClaimContext) -> mcp.CallToolResult:
            return Started(content=[], raw=created.model_extra or {})

        return [ResultClaim(result_type="task", model=_Created, resolve=hand_over)]


def offered_by(client: Client[Any]) -> bool:
    """Whether the server says that it runs tasks. The extension is defined for protocol 2026-07-28 and later."""
    can = client.server_capabilities
    return (
        client.protocol_version in MODERN_PROTOCOL_VERSIONS and can is not None and EXTENSION in (can.extensions or {})
    )


@dataclass(frozen=True)
class State:
    """One answer about a task, checked."""

    id: str
    status: str
    message: str
    pause: float  # seconds until the next look
    limit: float  # seconds that the task may take
    raw: dict[str, Any]


def read(raw: dict[str, Any], task_id: str | None = None) -> State:
    """Raises Refused with a text for the person when this is not a state of the task."""
    found = raw.get("taskId")
    if not isinstance(found, str) or not found or len(found) > MAX_ID:
        raise Refused("The server sent a task without a usable ID.")
    if task_id is not None and found != task_id:
        raise Refused("The server answered with the state of another task.")
    status = raw.get("status")
    if not isinstance(status, str) or status not in STATUSES:
        raise Refused("The server sent a task state that does not exist.")
    questions = raw.get("inputRequests")
    if isinstance(questions, dict) and len(questions) > MAX_QUESTIONS:
        raise Refused(f"The task asked more than {MAX_QUESTIONS} questions.")
    message, ttl, pause = raw.get("statusMessage"), _seconds(raw.get("ttlMs")), _seconds(raw.get("pollIntervalMs"))
    return State(
        id=found,
        status=status,
        message=said(message, found, SAID, lines=False),
        pause=min(MAX_PAUSE, max(MIN_PAUSE, pause or PAUSE)),
        limit=min(TASK_LIMIT, ttl or TASK_LIMIT),
        raw=raw,
    )


def said(text: Any, task_id: str, limit: int, lines: bool = True) -> str:
    """A text of the server about a task: cut, with hidden characters shown, and without the ID.

    On some servers, who knows the ID can read the result. Error texts often have it, and they go to the model.
    """
    if not isinstance(text, str):
        return ""
    if len(task_id) >= 8:  # a shorter one is no secret, and could be a part of any word
        text = text.replace(task_id, "(ID)")
    return visible(text[:limit], lines=lines)


def _seconds(value: Any) -> float | None:
    """A time in milliseconds. None for anything that is not a positive number."""
    if isinstance(value, bool) or not isinstance(value, int | float) or not value > 0:
        return None
    return value / 1000 if value < 1e12 else math.inf  # a very large int does not fit in a float


# One task -----------------------------------------------------------------------------------------------------


@dataclass
class Task:
    """Follows one task until it ends, and can stop it."""

    client: Client[Any]
    running: Running
    state: State
    ended: bool = False  # it has ended, or the server does not know it. So there is nothing to stop.
    _questions: dict[str, asyncio.Task[dict[str, Any]]] = field(default_factory=dict)  # until the answer is sent
    _answered: set[str] = field(default_factory=set)  # the server has these answers
    _asked: int = 0
    _missed: list[float] = field(default_factory=list)  # when the last looks failed, one after the other
    _ready: asyncio.Event = field(default_factory=asyncio.Event)

    async def follow(self) -> mcp.CallToolResult:
        """The result of the task. The app looks again after the time that the server suggests."""
        self._show("tools/call")
        look_now = self.state.status != "working"  # the first answer has no result and no question
        try:
            while True:
                if not look_now:
                    await self._wait()
                look_now = False
                try:
                    if answers := self._answers():
                        await self._send(answers)
                        self._missed.clear()
                        continue  # and give the server time to go on
                    self.state = read(await self._request("tasks/get"), self.state.id)
                except (MCPError, TimeoutError, ValidationError) as error:
                    self._miss(error)
                    self._over()
                    continue
                self._missed.clear()
                self.ended = self.state.status in ENDED
                self._show("tasks/get")
                if self.ended:
                    return self._result()
                self._over()
                self._ask()
        finally:
            for question in self._questions.values():
                question.cancel()

    def _miss(self, error: Exception) -> None:
        """A request about the task failed. Raises when there is no use in another try."""
        self._missed.append(time.monotonic())
        final = isinstance(error, MCPError) and error.code in FINAL_ERRORS
        if not final and (len(self._missed) < MISSES or self._missed[-1] - self._missed[0] < OUTAGE):
            return
        if isinstance(error, TimeoutError):  # for the caller, that is the limit of the whole call
            raise Refused("The server did not answer in time.") from None
        if isinstance(error, MCPError):
            raise MCPError(error.code, said(error.message, self.state.id, WHY)) from None
        raise error

    async def _wait(self) -> None:
        """Until it is time to look again, or until the person has answered. After a failed look, twice as long."""
        left = self.state.limit - self.running.clock.seconds
        pause = min(MAX_PAUSE, self.state.pause * 2 ** min(10, len(self._missed)))
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._ready.wait(), max(MIN_PAUSE, min(pause, left)))
        self._ready.clear()

    def _over(self) -> None:
        if self.running.clock.seconds >= self.state.limit:
            raise Refused(f"The task did not end within {_time(self.state.limit)}.")

    async def _request(self, method: str, **more: Any) -> dict[str, Any]:
        # `name_param` puts the ID in the header `Mcp-Name`, as the specification says for HTTP.
        wire = Method(method, _Params, _Any, name_param="taskId")
        params = _Params(task_id=self.state.id, **more)
        try:
            async with asyncio.timeout(REQUEST_LIMIT):
                found = await self.client.session.request(wire, params)
        except MCPError as error:
            self.ended = self.ended or (method == "tasks/get" and error.code == mcp.INVALID_PARAMS)
            raise
        raw = found.model_extra or {}
        if raw.get("resultType", "complete") != "complete":
            raise Refused(f"The server sent an answer that does not fit to {method}.")
        return raw

    def _show(self, method: str) -> None:
        """Tell the page. While the person fills in an answer, only a new status counts."""
        old = self.running.call.task
        state = self.state
        if old and self._questions and state.status == old.status:
            return
        answer = f"{state.status}: {state.message}" if state.message else state.status
        info = TaskInfo(state.id, state.status, state.message, _added(old.steps if old else (), method, answer))
        running = self.running.call.status == "running"
        default = "needs an answer" if state.status == "input_required" else "is running on the server"
        self.running.change(task=info, progress=(state.message or f"The task {default}.") if running else None)

    def _result(self) -> mcp.CallToolResult:
        raw = self.state.raw
        if self.state.status == "cancelled":
            raise Refused(f"The server stopped the task. {self.state.message}".strip())
        if self.state.status == "failed":
            error = raw.get("error")
            why = said(error.get("message"), self.state.id, WHY) if isinstance(error, dict) else ""
            raise Refused(f"The task failed. {why or self.state.message}".strip())
        result = raw.get("result")
        if not isinstance(result, dict) or result.get("resultType", "complete") != "complete":
            raise Refused("The task ended without a result.")
        try:
            return mcp.CallToolResult.model_validate(result, by_name=False)
        except (ValidationError, RecursionError):
            raise Refused("The task ended with something that is not the result of a tool.") from None

    # Questions of the server ----------------------------------------------------------------------------------

    def _ask(self) -> None:
        """Open what is new, and close what the server no longer waits for."""
        found = self.state.raw.get("inputRequests") if self.state.status == "input_required" else None
        wanted = found if isinstance(found, dict) else {}
        for key in [k for k in self._questions if k not in wanted]:
            self._questions.pop(key).cancel()
        # Until the server has worked in an answer, it still lists the question.
        for key in [k for k in wanted if k not in self._questions and k not in self._answered]:
            self._asked += 1
            if self._asked > MAX_QUESTIONS:
                raise Refused(f"The task asked more than {MAX_QUESTIONS} questions.")
            self._questions[key] = asyncio.create_task(self._answer(wanted[key]))
            self._questions[key].add_done_callback(lambda _: self._ready.set())

    def _answers(self) -> dict[str, Any]:
        """The answers, when all questions have one. A server can refuse a part of them, so they go out together."""
        done = [question for question in self._questions.values() if question.done()]
        for question in done:
            question.result()  # raises when it could not be shown. Then the task cannot go on.
        complete = len(done) == len(self._questions)
        return {key: question.result() for key, question in self._questions.items()} if complete else {}

    async def _answer(self, raw: Any) -> dict[str, Any]:
        """A question inside a task goes the same way as one outside of it."""
        try:
            request = mcp.ElicitRequest.model_validate(raw, by_name=False)
        except (ValidationError, RecursionError):
            raise Refused("The task needs something that this app cannot give.") from None
        context = ClientRequestContext(session=self.client.session, request_id="task")
        answer = await self.client.session.dispatch_input_request(context, request)
        if isinstance(answer, mcp.ErrorData):
            why = said(answer.message, self.state.id, SAID)
            raise Refused(f"The question of the task could not be shown. {why}".strip())
        return answer.model_dump(by_alias=True, mode="json", exclude_none=True)

    async def _send(self, answers: dict[str, Any]) -> None:
        await self._request("tasks/update", input_responses=answers)
        self._answered |= set(answers)
        self._questions.clear()
        self._note("tasks/update", ", ".join(str(answer.get("action")) for answer in answers.values()))

    def _note(self, method: str, answer: str) -> None:
        if info := self.running.call.task:
            self.running.change(task=replace(info, steps=_added(info.steps, method, answer)))

    def _say(self, note: str) -> None:
        if info := self.running.call.task:
            state = self.state
            self.running.change(task=replace(info, status=state.status, message=state.message, note=note))

    # Stop -----------------------------------------------------------------------------------------------------

    async def stop(self) -> None:
        """Ask the server to stop the task, and look for a moment whether it did. A server does not have to."""
        if self.ended:
            return
        if self.running.call.task is None:  # stopped before the ID was here
            self._show("tools/call")
        self._say(STOPPING)
        until = time.monotonic() + STOP_LIMIT
        note, last = NOT_SURE, False
        try:
            # Whatever goes wrong here, the person reads that the app does not know.
            with contextlib.suppress(Exception):
                async with asyncio.timeout(STOP_LIMIT + 5):  # the last look gets some time too
                    await self._request("tasks/cancel")
                    self._note("tasks/cancel", "accepted")
                    while True:
                        self.state = read(await self._request("tasks/get"), self.state.id)
                        self._note("tasks/get", self.state.status)
                        if self.state.status in ENDED:
                            note = STOPPED if self.state.status == "cancelled" else TOO_LATE
                        if last or note != NOT_SURE:
                            break
                        left = max(0.0, until - time.monotonic())
                        last = self.state.pause >= left
                        await asyncio.sleep(min(self.state.pause, left))
        finally:
            self._say(note)


def _added(steps: tuple[TaskStep, ...], method: str, answer: str) -> tuple[TaskStep, ...]:
    """The log of the task. The same answer again only counts up."""
    if steps and (steps[-1].method, steps[-1].answer) == (method, answer):
        return (*steps[:-1], replace(steps[-1], times=steps[-1].times + 1))
    return (*steps, TaskStep(method, answer))[-MAX_STEPS:]


def _time(seconds: float) -> str:
    return f"{seconds / 60:.0f} minutes" if seconds >= 120 else f"{seconds:g} seconds"
