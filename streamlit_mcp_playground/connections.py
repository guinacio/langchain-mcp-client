"""One owner task for each server. It opens the client, waits, and closes the client.

Pages never touch this. They read `Connection.view` and send commands through the workspace.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import os
import tempfile
import time
from collections.abc import Callable, Coroutine
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx2
from fastmcp import Client
from fastmcp.client.elicitation import ElicitResult
from fastmcp.client.transports import StdioTransport, StreamableHttpTransport
from fastmcp.skills import SkillsClientExtension
from mcp import MCPError
from mcp import types as mcp
from pydantic import ValidationError

from . import convert, skills, tasks
from .asks import Asks
from .calls import Progress, Running, Update, outcome
from .clock import Clock
from .oauth import SignIn
from .security import Home, Refused, Rules, check_url, client_factory, environment, redact, token_auth, visible
from .types import Ask, ContentBlock, Fetch, ServerView, SkillFile, SkillInfo, StdioServer

CONNECT_LIMIT = 90.0  # seconds. The first start of a `uvx` or `npx` server downloads it.
CALL_LIMIT = 300.0
LIST_LIMIT = 30.0
LOG_SHOWN = 4000
REFRESH_PAUSE = 1.0
SETTLE_LIMIT = 3.0  # to stop the tasks of a server before the client closes
MAX_EVENT = 32 * 1024 * 1024

_current: ContextVar[Running | None] = ContextVar("current_call", default=None)


class Connection:
    def __init__(
        self,
        view: ServerView,
        *,
        rules: Rules,
        asks: Asks,
        on_change: Callable[[], None],
        secret: str | None = None,
        limit: float = CONNECT_LIMIT,
    ) -> None:
        self.view = view
        self._rules, self._asks, self._on_change, self._secret, self._limit = rules, asks, on_change, secret, limit
        self._client: Client[Any] | None = None
        self._stop = asyncio.Event()
        self._clock = Clock()
        self._running: dict[str, Running] = {}
        self._fetching: set[Clock] = set()  # reads and prompts in progress
        self._loose_asks: set[str] = set()  # questions that could belong to more than one call
        self._ids = itertools.count(1)
        self._log: Path | None = None
        self._sign_in: asyncio.Task[None] | None = None
        self._given_up: str | None = None
        self._refresh = asyncio.Event()
        self._following: set[str] = set()  # calls in progress on a server that can turn them into tasks
        self._leaving: set[asyncio.Task[None]] = set()  # calls that the person stopped, and the server must hear of it
        self._ending = asyncio.Event()  # the client is about to close
        self._http_status = 200  # the last one. The library does not pass it on with an error.
        self._task = asyncio.create_task(self._own())

    @property
    def client(self) -> Client[Any]:
        if self._client is None:
            raise Refused(f"{self.view.server.name} is not connected.")
        return self._client

    @property
    def leaving(self) -> bool:
        """The server is being asked to stop a task. What it says is still to come."""
        return bool(self._leaving)

    def _set(self, **changes: Any) -> None:
        self.view = replace(self.view, **changes)
        self._on_change()

    # Life of the connection -----------------------------------------------------------------------------------

    async def _own(self) -> None:
        owner = asyncio.current_task()
        timer = asyncio.create_task(self._give_up_after(owner))
        try:
            client = Client(
                self._transport(),
                elicitation_handler=self._on_elicitation,
                message_handler=self._on_message,
                log_handler=_no_log,
                client_info=mcp.Implementation(name="mcp-playground", version="2"),
                # The first one only says that this app knows skills (SEP-2640).
                extensions=[SkillsClientExtension(), tasks.TasksClientExtension()],
            )
            async with client:
                # The library drops a result that does not match the output schema. This app shows it, and says so.
                client.session.validate_tool_result = _accept_any
                lists = await self._lists(client)
                timer.cancel()
                self._client = client
                self._close_sign_in()
                self._set(status="ready", error=None, protocol=client.protocol_version, log=self._read_log(), **lists)
                await self._wait(client)
                await self._settle()
        except asyncio.CancelledError:
            if self._given_up is None:
                self._set(status="closed", log=self._read_log())
                raise
            self._set(status="failed", error=self._given_up, log=self._read_log())
        except Exception as error:  # any failure to connect ends here, and the person reads why
            needs_sign_in, text = explain(error, self._http_status)
            text = redact(self._given_up or text, [self._secret])
            self._set(status="needs_sign_in" if needs_sign_in else "failed", error=text, log=self._read_log())
        else:
            if self._stop.is_set():
                self._set(status="closed", error=None, log=self._read_log())
            else:
                self._set(status="failed", error="The server closed the connection.", log=self._read_log())
        finally:
            timer.cancel()
            self._client = None
            self._ending.set()
            for job in self._leaving:
                job.cancel()
            self._close_sign_in()
            if self._log:
                self._log.unlink(missing_ok=True)

    def _transport(self) -> StdioTransport | StreamableHttpTransport:
        server = self.view.server
        if isinstance(server, StdioServer):
            handle, name = tempfile.mkstemp(prefix="mcp-playground-", suffix=".log")
            os.close(handle)
            self._log = Path(name)
            return StdioTransport(
                server.command,
                list(server.args),
                env=environment(server),
                cwd=server.cwd,
                keep_alive=False,
                log_file=self._log,
            )
        check_url(server.url)
        home = Home(server.url)
        auth = SignIn(server, self._rules, self._show_sign_in, home) if server.auth == "oauth" else None
        return StreamableHttpTransport(
            server.url,
            auth=auth or token_auth(server, self._secret),
            httpx_client_factory=client_factory(self._rules, self._note_status, home),
            max_sse_event_size=MAX_EVENT,
        )

    def _note_status(self, status: int) -> None:
        self._http_status = status

    async def _give_up_after(self, owner: asyncio.Task[None] | None) -> None:
        await self._clock.reaches(self._limit)
        self._give_up(f"No answer after {self._limit:.0f} seconds.", owner)

    def _give_up(self, why: str, owner: asyncio.Task[None] | None = None) -> None:
        self._given_up = why
        (owner or self._task).cancel()

    async def _wait(self, client: Client[Any]) -> None:
        """Until the person disconnects, or the server goes away."""
        while client.is_connected() and not self._lost(client):
            stop, refresh = asyncio.create_task(self._stop.wait()), asyncio.create_task(self._refresh.wait())
            try:
                await asyncio.wait({stop, refresh}, timeout=2, return_when=asyncio.FIRST_COMPLETED)
            finally:
                stop.cancel()
                refresh.cancel()
            if self._stop.is_set():
                return
            if self._refresh.is_set():
                self._refresh.clear()
                await self._look_again(client)
                # A server could announce a change after each read.
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self._stop.wait(), REFRESH_PAUSE)
            log = self._read_log()
            if log != self.view.log:
                self._set(log=log)

    async def _settle(self) -> None:
        """End the calls that are, or could become, a task. On a disconnect the server is first asked to stop them."""
        self._ending.set()
        end = time.monotonic() + SETTLE_LIMIT
        while (self._following or (self._stop.is_set() and self._leaving)) and time.monotonic() < end:  # noqa: ASYNC110
            await asyncio.sleep(0.02)  # both sets change on their own, and one after the other

    async def _look_again(self, client: Client[Any]) -> None:
        """Read the lists again. When that fails, the old lists stay and the connection too."""
        work = asyncio.create_task(self._lists(client, again=True))
        stop = asyncio.create_task(self._stop.wait())
        try:
            await asyncio.wait({work, stop}, timeout=LIST_LIMIT, return_when=asyncio.FIRST_COMPLETED)
            if work.done():
                self._set(error=None, **work.result())
            elif not self._stop.is_set():
                raise TimeoutError
        except Exception as error:
            text = redact(explain(error, self._http_status)[1], [self._secret])
            self._set(error=f"The lists could not be read again. {text}")
        finally:
            for task in (work, stop):
                task.cancel()
            await asyncio.gather(work, stop, return_exceptions=True)

    @staticmethod
    def _lost(client: Client[Any]) -> bool:
        """Whether a stdio server has ended. FastMCP has no public way to ask, so a missing check means "no"."""
        check = getattr(client.transport, "_is_session_dead", None)
        return bool(check and check())

    async def _lists(self, client: Client[Any], again: bool = False) -> dict[str, Any]:
        """The first time, a server without working resources or prompts can still be used for its tools."""

        async def items(work: Any, make: Callable[[Any], Any]) -> tuple[Any, ...]:
            try:
                return tuple(make(item) for item in await work)
            except MCPError as error:
                if again and error.code != mcp.METHOD_NOT_FOUND:
                    raise
                return ()

        can = client.server_capabilities
        found: dict[str, Any] = {"tools": (), "resources": (), "prompts": (), "has_tasks": tasks.offered_by(client)}
        if can is None or can.tools is not None:
            found["tools"] = tuple(convert.tool(raw) for raw in await client.list_tools())
        if can is None or can.resources is not None:
            found["resources"] = await items(client.list_resources(), convert.resource)
            found["resources"] += await items(client.list_resource_templates(), convert.template)
        if can is None or can.prompts is not None:
            found["prompts"] = await items(client.list_prompts(), convert.prompt)
        return found | await self._skills(client)

    async def _skills(self, client: Client[Any]) -> dict[str, Any]:
        """The skills that the server lists. Only the list: no file of a skill is fetched before it is needed."""
        if not skills.offered_by(client):
            return {"has_skills": False, "skills": (), "skills_note": ""}
        try:
            found, note = await asyncio.wait_for(skills.listed(client), LIST_LIMIT)
        except Exception as error:  # a server with a broken list of skills can still be used for the rest
            text = redact(explain(error, self._http_status)[1], [self._secret])
            return {
                "has_skills": True,
                "skills": self.view.skills,
                "skills_note": f"The list could not be read. {visible(text[:300], lines=False)}",
            }
        # A skill that was found by its address stays, unless the list now has it.
        extra = tuple(s for s in self.view.skills if not s.listed and all(s.uri != f.uri for f in found))
        return {"has_skills": True, "skills": (*found, *extra), "skills_note": note}

    def keep_skill(self, info: SkillInfo) -> None:
        """Add an entry that `skills/get` sent, or put it in the place of the old one."""
        old = next((s for s in self.view.skills if s.uri == info.uri), None)
        if old is None:
            self._set(skills=(*self.view.skills, info))
            return
        info = replace(info, listed=old.listed)  # a skill of the list stays one
        self._set(skills=tuple(info if s is old else s for s in self.view.skills))

    async def _on_message(self, message: Any) -> None:
        if "ListChanged" in type(getattr(message, "root", message)).__name__:
            self._refresh.set()

    def refresh(self) -> None:
        self._refresh.set()

    async def close(self) -> None:
        self._secret = None
        self._stop.set()
        if self._client is None:
            self._task.cancel()
        await asyncio.wait({self._task}, timeout=10)
        if not self._task.done():
            self._task.cancel()
            await asyncio.wait({self._task}, timeout=5)

    def _read_log(self) -> str:
        if not self._log or not self._log.exists():
            return self.view.log
        with self._log.open("rb") as file:
            file.seek(0, os.SEEK_END)
            file.seek(max(0, file.tell() - LOG_SHOWN))
            return file.read().decode(errors="replace").strip()

    # Questions from the server --------------------------------------------------------------------------------

    async def _show_sign_in(self, url: str) -> None:
        self._close_sign_in()
        self._sign_in = asyncio.create_task(self._wait_for_sign_in(url))

    async def _wait_for_sign_in(self, url: str) -> None:
        name = self.view.server.name
        before = self.view.status
        self._set(status="needs_sign_in", error=None)
        try:
            with self._clock.paused():
                # The person opens the page and signs in. The callback ends the wait. An answer means "cancel".
                await self._asks.ask(
                    Ask(self._asks.new_id(), "sign_in", name, None, f"{name} asks you to sign in.", url=url)
                )
            self._give_up("You cancelled the sign-in.")
        finally:
            if self.view.status == "needs_sign_in" and before != "needs_sign_in":
                self._set(status=before)

    def _close_sign_in(self) -> None:
        if self._sign_in:
            self._sign_in.cancel()
            self._sign_in = None

    async def _on_elicitation(self, message: str, _type: Any, params: Any, _context: Any) -> ElicitResult[Any]:
        # On a modern connection this runs inside the call. On a legacy one it runs in the receive loop, so the call
        # is known only when there is exactly one.
        running = _current.get()
        if running is None and len(self._running) == 1:
            running = next(iter(self._running.values()))
        if running and running.over:
            raise Refused("The call was stopped.")
        form = isinstance(params, mcp.ElicitRequestFormParams)
        ask = Ask(
            id=self._asks.new_id(),
            kind="form" if form else "url",
            server=self.view.server.name,
            call_id=running.call.id if running else None,
            message=message,
            schema=params.requested_schema if form else None,
            url=None if form else check_url(str(params.url)),
        )
        group = running.asks if running else self._loose_asks
        group.add(ask.id)
        clocks = [r.clock for r in ([running] if running else self._running.values())]
        clocks += [] if running else list(self._fetching)
        clocks += [running.turn_clock] if running and running.turn_clock else []
        if running:
            running.sent = None
        answer = await _with_paused(clocks, self._asks.ask(ask))
        if running:
            running.sent = time.monotonic()
        return ElicitResult(action=answer.action, content=answer.content if form else None)

    # Commands -------------------------------------------------------------------------------------------------

    async def call(self, running: Running, update: Update, limit: float = CALL_LIMIT) -> mcp.CallToolResult | None:
        """Run one tool. `update` gets every state of the call. Returns None when the call itself failed."""
        running.clock, running.update = Clock(), update
        if self._client is None:
            running.change(status="error", duration_ms=0, error=f"{self.view.server.name} is not connected.")
            return None
        token = _current.set(running)
        self._running[running.call.id] = running
        running.change(status="running")
        task: tasks.Task | None = None
        if tasks.offered_by(self._client):
            self._following.add(running.call.id)
        try:
            result = await self._send(self._client, running, limit)
            if isinstance(result, tasks.Started):
                task = _task(self._client, running, result)
                result = await self._until_the_end(asyncio.create_task(task.follow()))
            took = running.clock.ms
            tool = next((t for t in self.view.tools if t.name == running.call.tool), None)
            found = await outcome(result, tool)
        except asyncio.CancelledError:
            running.change(status="cancelled", duration_ms=running.clock.ms, progress=None)
            raise
        except TimeoutError:
            text = f"No result after {limit:.0f} seconds. It may still be running on the server."
            running.change(status="error", duration_ms=running.clock.ms, error=text, progress=None)
            return None
        except Exception as error:  # the person reads why, and the model gets the same text
            text = redact(explain(error, self._http_status)[1], [self._secret])
            running.change(status="error", duration_ms=running.clock.ms, error=text, progress=None)
            return None
        finally:
            _current.reset(token)
            self._running.pop(running.call.id, None)
            # On a legacy connection the question does not run inside the call, so it does not end with it.
            self._asks.close(running.asks)
            self._close_loose_asks()
            running.over = True
            self._following.discard(running.call.id)
            if task and not task.ended:
                self._leave(task.stop())
        running.change(progress=None, duration_ms=took, **found)
        return result

    async def _send(self, client: Client[Any], running: Running, limit: float) -> mcp.CallToolResult:
        """The request `tools/call`, until the server answers it."""
        progress = Progress(running)
        call, running.sent = running.call, time.monotonic()
        request = client.call_tool_mcp(call.tool, call.arguments, progress_handler=progress.report)
        try:
            if not tasks.offered_by(client):
                return await running.clock.run(request, limit)
            work = asyncio.create_task(request)
            try:
                return await running.clock.run(self._until_the_end(asyncio.shield(work)), limit)
            except (asyncio.CancelledError, Refused):
                if running.sent is None:  # a question is open. No answer may go out any more.
                    work.cancel()
                self._leave(self._late(client, running, work))
                raise
            except TimeoutError:
                await _cancelled(work)
                raise
        finally:
            progress.close()

    @staticmethod
    async def _late(client: Client[Any], running: Running, work: asyncio.Task[mcp.CallToolResult]) -> None:
        """The call ended here before the server answered.

        The answer can be the ID of a task, and without it nobody can stop the task. So this waits for a moment. When
        the server takes longer, it runs the tool as an ordinary call, and that ends together with the request.
        """
        try:
            left = tasks.CREATED_WITHIN - (time.monotonic() - (running.sent or 0))
            await asyncio.wait({work}, timeout=max(0.0, left))
            if not work.done() or work.cancelled() or work.exception():
                return
            if isinstance(found := work.result(), tasks.Started):
                await _task(client, running, found).stop()
            elif running.call.status == "cancelled":
                running.change(error="The tool had already finished on the server.")
        except Refused:
            pass  # a task that this app cannot name, so it cannot stop it
        finally:
            await _cancelled(work)

    async def _until_the_end(self, work: asyncio.Future[mcp.CallToolResult]) -> mcp.CallToolResult:
        """The result of `work`. When the client closes, nothing can end here any more."""
        ending = asyncio.create_task(self._ending.wait())
        try:
            await asyncio.wait({work, ending}, return_when=asyncio.FIRST_COMPLETED)
            if work.done():
                return work.result()
            raise Refused("The connection ended before the call did.")
        finally:
            ending.cancel()
            await _cancelled(work)

    def _leave(self, work: Coroutine[Any, Any, None]) -> None:
        job = asyncio.create_task(work)
        self._leaving.add(job)

        def done(_: object) -> None:
            self._leaving.discard(job)
            self._on_change()

        job.add_done_callback(done)

    async def read(self, fetch: Fetch, uri: str, update: Callable[[Fetch], None]) -> None:
        async def work() -> dict[str, Any]:
            return {"content": tuple(convert.contents(raw) for raw in await self.client.read_resource(uri))}

        await self._fetch(fetch, work, update)

    async def prompt(self, fetch: Fetch, name: str, arguments: dict[str, str], update: Callable[[Fetch], None]) -> None:
        async def work() -> dict[str, Any]:
            result = await self.client.get_prompt(name, arguments)
            return {"messages": tuple((m.role, convert.block(m.content)) for m in result.messages)}

        await self._fetch(fetch, work, update)

    async def skill_entry(self, fetch: Fetch, uri: str, update: Callable[[Fetch], None]) -> None:
        """Look up a skill by its address, for the person."""

        async def work() -> dict[str, Any]:
            self.keep_skill(await skills.one(self.client, uri))
            return {}

        await self._fetch(fetch, work, update)

    async def skill_file(self, fetch: Fetch, info: SkillInfo, file: SkillFile, update: Callable[[Fetch], None]) -> None:
        """Read one file of a skill for the person. It is checked like a file for the model."""

        async def work() -> dict[str, Any]:
            try:
                content = await skills.read(self.client, info, file)
            except MCPError as error:
                said = visible((error.message or "")[:300], lines=False)
                raise Refused(f"The server did not send the file. {said}".strip()) from None
            text = skills.shown(content)  # the page shows less than this. All of it would hold up other sessions.
            if text is None:
                return {"content": (ContentBlock("file", data=content, uri=file.uri),)}
            return {"content": (ContentBlock("text", text=text, uri=file.uri),)}

        await self._fetch(fetch, work, update)

    async def _fetch(self, fetch: Fetch, work: Callable[[], Any], update: Callable[[Fetch], None]) -> None:
        started = time.monotonic()
        try:
            found = await self._clock_for_fetch(work)
            fetch = replace(fetch, status="done", **found)
        except TimeoutError:
            fetch = replace(fetch, status="error", error=f"No answer after {CALL_LIMIT:.0f} seconds.")
        except Exception as error:
            fetch = replace(fetch, status="error", error=redact(explain(error, self._http_status)[1], [self._secret]))
        update(replace(fetch, duration_ms=round((time.monotonic() - started) * 1000)))

    async def _clock_for_fetch(self, work: Callable[[], Any]) -> dict[str, Any]:
        clock = Clock()
        self._fetching.add(clock)
        try:
            return await clock.run(work(), CALL_LIMIT)
        finally:
            self._fetching.discard(clock)
            self._close_loose_asks()

    def _close_loose_asks(self) -> None:
        if not self._running and not self._fetching:
            self._asks.close(self._loose_asks)
            self._loose_asks.clear()


def _task(client: Client[Any], running: Running, started: tasks.Started) -> tasks.Task:
    if not tasks.offered_by(client):
        raise Refused("The server answered with a task, but it did not say that it supports tasks.")
    return tasks.Task(client, running, tasks.read(started.raw))


async def _cancelled(work: asyncio.Future[Any]) -> None:
    work.cancel()
    await asyncio.gather(work, return_exceptions=True)


async def _with_paused(clocks: list[Clock], work: Any) -> Any:
    if not clocks:
        return await work
    with clocks[0].paused():
        return await _with_paused(clocks[1:], work)


async def _no_log(_message: Any) -> None:
    """Without this, the library prints each log message of a server, and a flood of them stops all sessions."""


async def _accept_any(name: str, result: Any) -> None:
    """Takes the place of the check in the library. See `convert.schema_errors` for the check of this app."""


def explain(error: BaseException, http_status: int = 200) -> tuple[bool, str]:
    """Whether the server wants a sign-in, and a text for the person."""
    chain = list(_causes(error))
    for cause in chain:
        if isinstance(cause, httpx2.HTTPStatusError):
            return _http(cause.response.status_code)
    for cause in chain:
        if isinstance(cause, Refused):
            return False, str(cause)
        if isinstance(cause, MCPError):
            if http_status >= 400 and cause.code == mcp.INTERNAL_ERROR:
                return _http(http_status)
            return False, cause.message or f"The server sent error {cause.code}."
        if isinstance(cause, ValidationError):  # its own text is long and has an address in it
            first = cause.errors(include_url=False, include_input=False)[0]
            what = f"{'.'.join(str(part) for part in first['loc'])}: {first['msg']}"
            return False, f"The server sent an answer that is not valid. {visible(what[:300], lines=False)}"
        if isinstance(cause, FileNotFoundError):
            return False, f"The command was not found: {cause.filename or ''}".strip(": ")
        if isinstance(cause, PermissionError):
            return False, f"The command cannot be run: {cause.filename or ''}".strip(": ")
        if isinstance(cause, httpx2.TimeoutException | TimeoutError):
            return False, "The server did not answer in time."
        if isinstance(cause, httpx2.ConnectError):
            return False, f"The server could not be reached. {cause}".strip()
        if isinstance(cause, httpx2.HTTPError):
            return False, f"The connection failed: {type(cause).__name__}."
    last = chain[0]
    return False, f"{type(last).__name__}: {last}" if str(last) else type(last).__name__


def _http(status: int) -> tuple[bool, str]:
    if status == 401:
        return True, "The server asks for a sign-in or a token."
    if status == 403:
        return True, "The server refused access (HTTP 403)."
    return False, f"The server answered with HTTP {status}."


def _causes(error: BaseException | None, depth: int = 0):
    """The error, what caused it, and what is inside a group."""
    if error is None or depth > 12:
        return
    yield error
    if isinstance(error, BaseExceptionGroup):
        for inner in error.exceptions:
            yield from _causes(inner, depth + 1)
    yield from _causes(error.__cause__ or error.__context__, depth + 1)
