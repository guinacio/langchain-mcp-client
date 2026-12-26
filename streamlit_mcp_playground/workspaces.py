"""The connections, calls and history of one browser session, and the table of all sessions.

Pages call the methods here. They return at once. The work happens on the background loop.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import secrets
import sys
import tempfile
import time
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from . import agent, models, skills
from .asks import Asks
from .calls import Running
from .connections import Connection, explain
from .loop import Loop
from .runs import Run, closed_history
from .security import Refused, Rules, check_command, check_url, fingerprint, kind_of, must_ask, redact, token_auth
from .skill_tools import NAMES as SKILL_TOOLS
from .skill_tools import Shelf, SkillTools
from .types import (
    Answer,
    Ask,
    Attachment,
    ContentBlock,
    Fetch,
    ModelChoice,
    Policy,
    RunFailed,
    RunFinished,
    Server,
    ServerView,
    SkillInfo,
    StdioServer,
    TaskInfo,
    ToolCall,
    ToolCallChanged,
    TurnView,
)

LEASE = 150.0  # seconds without a sign of life from the page
SWEEP = 15.0
MAX_SERVERS = 30
KEPT = 200  # manual calls and reads in one session
EXAMPLE = StdioServer("library", sys.executable, ("-m", "streamlit_mcp_playground.example_server"))
BROWSER = StdioServer("browser", "npx", ("-y", "@playwright/mcp@latest", "--isolated"))
log = logging.getLogger(__name__)


def browser_example() -> StdioServer:
    """Playwright MCP, for a dialog that a person still has to confirm.

    It saves pages and pictures in its folder, and its tools can read files there. So it gets its own empty folder.
    """
    return replace(BROWSER, cwd=tempfile.mkdtemp(prefix="mcp-playground-browser-"))


class Workspace:
    def __init__(self, loop: Loop, rules: Rules) -> None:
        self.rules, self._loop = rules, loop
        self.version = 0  # goes up with every change, so a page knows when to draw again
        self.renewed = time.monotonic()
        self.policy: Policy = "unless_read_only"
        self.closed = False
        self.pressed: tuple[str, Any, float] | None = None  # a click that the page has not handled yet
        self._connections: dict[str, Connection] = {}
        self._idle: dict[str, ServerView] = {}  # in the list, but never started or closed
        self._order: list[str] = []
        self._secrets: dict[str, str] = {}
        self._confirmed: set[str] = set()
        self._asks = Asks(self._changed)
        self._ids, self.mark = itertools.count(1), secrets.token_hex(3)
        self._hues = itertools.count()
        self._runs: list[Run] = []
        self._turn: asyncio.Task[None] | None = None
        self._history: list[BaseMessage] = []
        self._calls: dict[str, ToolCall] = {}
        self._call_tasks: dict[str, asyncio.Task[Any]] = {}
        self._fetches: dict[str, Fetch] = {}
        self._hidden: set[str] = set()  # every key and token of this session, also of removed servers
        self.shelf = Shelf()  # what the person decided about skills

    def _changed(self, *_: object) -> None:
        self.version += 1

    def _id(self, prefix: str) -> str:
        """Unique also between sessions, because a page can still hold an ID of a session that ended."""
        return f"{prefix}{next(self._ids)}-{self.mark}"

    # What pages read ------------------------------------------------------------------------------------------

    def servers(self) -> list[ServerView]:
        found = []
        for name in list(self._order):
            connection = self._connections.get(name)
            view = connection.view if connection else self._idle.get(name)
            if view:
                found.append(view)
        return found

    def server(self, name: str) -> ServerView | None:
        return next((view for view in self.servers() if view.server.name == name), None)

    def asks(self) -> tuple[Ask, ...]:
        return self._asks.open()

    def turns(self) -> list[TurnView]:
        return [run.view() for run in list(self._runs)]

    def call(self, call_id: str) -> ToolCall | None:
        return self._calls.get(call_id)

    def fetched(self, fetch_id: str | None) -> Fetch | None:
        return self._fetches.get(fetch_id or "")

    @property
    def answering(self) -> bool:
        return bool(self._runs) and self._runs[-1].active

    @property
    def busy(self) -> bool:
        """Something can change without a click, so the page has to look again soon."""
        return (
            self.answering
            or any(v.status == "connecting" for v in self.servers())
            or any(c.status in {"running", "waiting"} for c in list(self._calls.values()))
            or any(f.status == "running" for f in list(self._fetches.values()))
            or any(c.leaving for c in list(self._connections.values()))
            or bool(self.asks())
        )

    # Servers --------------------------------------------------------------------------------------------------

    def add_example(self) -> str:
        """The one command that needs no question. It is fixed in the code."""
        if len(self._order) >= MAX_SERVERS or (self.rules.shared and any(v.example for v in self.servers())):
            raise Refused("There already is an example server." if self.rules.shared else "Remove a server first.")
        name = self._free_name(EXAMPLE.name)
        self._loop.call(self._start(replace(EXAMPLE, name=name), None, example=True))
        return name

    def confirm(self, server: StdioServer) -> None:
        """The person has seen this exact command and allowed it."""
        self._confirmed.add(fingerprint(server))

    def add(self, server: Server, secret: str | None = None, replaces: str | None = None) -> str:
        """Check the rules and connect. Raises Refused with a text for the person."""
        name = server.name.strip()
        if not name:
            raise Refused("Enter a name.")
        if len(name) > 60 or not name.isprintable():
            raise Refused("Use a shorter name, without special characters.")
        if name in self._order and name != replaces:
            raise Refused(f"There already is a server with the name {name}.")
        if len(self._order) >= MAX_SERVERS and replaces is None:
            raise Refused(f"There are already {MAX_SERVERS} servers. Remove one first.")
        server = replace(server, name=name)
        self._check(server, secret)
        self._loop.call(self._start(server, secret, replaces=replaces), timeout=30)
        return name

    def _check(self, server: Server, secret: str | None) -> None:
        if isinstance(server, StdioServer):
            check_command(server, self.rules, self._confirmed)
            return
        check_url(server.url)
        token_auth(server, secret)
        if server.auth == "oauth" and self.rules.shared:
            raise Refused("OAuth sign-in works only when the app runs on your own computer.")

    def list_only(self, server: Server) -> None:
        """Put an imported server in the list. It does not start."""
        name = self._free_name(server.name)
        if len(self._order) >= MAX_SERVERS:
            raise Refused(f"There are already {MAX_SERVERS} servers. Remove one first.")
        self._secrets.pop(name, None)
        self._idle[name] = ServerView(replace(server, name=name), "closed", hue=next(self._hues))
        self._order.append(name)
        self._changed()

    def _free_name(self, name: str) -> str:
        names = (f"{name}{suffix}" for suffix in itertools.chain([""], (f"-{n}" for n in itertools.count(2))))
        return next(candidate for candidate in names if candidate not in self._order)

    async def _start(
        self, server: Server, secret: str | None, *, example: bool = False, replaces: str | None = None
    ) -> None:
        if self.closed:
            return
        old = self.server(replaces) if replaces else None
        if old:
            await self._end(old.server.name)
            if self.closed:  # in the meantime
                return
        hue = old.hue if old else next(self._hues)
        view = ServerView(server, "connecting", example=example, hue=hue)
        if old and old.server.name in self._order:
            self._order[self._order.index(old.server.name)] = server.name
        else:
            self._order.append(server.name)
        self._idle.pop(old.server.name if old else "", None)
        # A token belongs to the settings it was entered with. It must not reach a later server with the old name.
        for name in {server.name, old.server.name if old else server.name}:
            self._secrets.pop(name, None)
        if secret:
            self._secrets[server.name] = secret
            self._hidden.add(secret)
        self._connections[server.name] = Connection(
            view, rules=self.rules, asks=self._asks, on_change=self._changed, secret=secret
        )
        self._changed()

    async def _end(self, name: str) -> None:
        connection = self._connections.pop(name, None)
        self.shelf.forget(name)  # a later server with this name is another server
        if connection:
            await connection.close()
            self._idle[name] = replace(connection.view, status="closed", error=None)
        self._changed()

    def reconnect(self, name: str) -> None:
        """Connect again with the same settings. The command must still be confirmed."""
        view = self.server(name)
        if view is None:
            return
        secret = self._secrets.get(name)
        if not view.example:
            self._check(view.server, secret)
        self._loop.call(self._start(view.server, secret, example=view.example, replaces=name), timeout=30)

    def disconnect(self, name: str) -> None:
        self._loop.call(self._end(name), timeout=30)

    def remove(self, name: str) -> None:
        self.disconnect(name)
        self.shelf.forget(name, removed=True)
        self._idle.pop(name, None)
        self._secrets.pop(name, None)
        if name in self._order:
            self._order.remove(name)
        self._changed()

    def refresh(self, name: str) -> None:
        async def work() -> None:
            if connection := self._connections.get(name):
                connection.refresh()

        self._loop.call(work())

    # Calls by the person --------------------------------------------------------------------------------------

    def run_tool(self, server: str, tool: str, arguments: dict[str, Any]) -> str:
        view = self.server(server)
        info = next((t for t in view.tools if t.name == tool), None) if view else None
        if view is None or info is None or view.status != "ready":
            raise Refused(f"{server} is not connected.")
        connection = self._connections.get(server)
        call = ToolCall(self._id("m"), server, tool, arguments, "person", "running", datetime.now(UTC), kind_of(info))
        self._save(self._calls, call)

        async def work() -> None:
            try:
                now = call
                if must_ask(info, self.policy, "person"):
                    self._save(self._calls, replace(call, status="waiting"))
                    ask = Ask(self._asks.new_id(), "approval", server, call.id, "", arguments=arguments, tool=info)
                    if (await self._asks.ask(ask)).action != "accept":
                        self._save(self._calls, replace(call, status="declined", asked=True, duration_ms=0))
                        return
                    now = replace(call, asked=True)
                # The answer was for this tool on this connection, not for another one with the same name.
                if connection is None or self._connections.get(server) is not connection:
                    raise Refused(f"{server} was disconnected or changed. Run the tool again.")
                if info not in connection.view.tools:
                    raise Refused(f"{server} changed this tool. Look at it and run it again.")
                await connection.call(Running(now), lambda c: self._save(self._calls, c))
            except asyncio.CancelledError:
                last = self._calls[call.id]
                if last.status in {"running", "waiting"}:
                    self._save(self._calls, replace(last, status="cancelled", duration_ms=0))
                raise
            except Refused as error:
                self._save(self._calls, replace(call, status="error", error=str(error), duration_ms=0))

        self._spawn(call.id, work())
        return call.id

    def _spawn(self, key: str, work: Any) -> None:
        async def start() -> None:
            task = self._call_tasks[key] = asyncio.create_task(work)
            task.add_done_callback(lambda _: self._call_tasks.pop(key, None))

        self._loop.call(start())

    def _save(self, table: dict[str, Any], item: Any) -> None:
        table[item.id] = item
        while len(table) > KEPT:
            table.pop(next(iter(table)))
        self._changed()

    def cancel_call(self, call_id: str) -> None:
        async def work() -> None:
            if task := self._call_tasks.get(call_id):
                task.cancel()

        self._loop.call(work())

    def read(self, server: str, uri: str) -> str:
        return self._fetch(server, uri, lambda c, f, save: c.read(f, uri, save))

    def fill_prompt(self, server: str, name: str, arguments: dict[str, str]) -> str:
        return self._fetch(server, name, lambda c, f, save: c.prompt(f, name, arguments, save))

    def _fetch(self, server: str, label: str, start: Any) -> str:
        connection = self._connections.get(server)
        if connection is None or connection.view.status != "ready":
            raise Refused(f"{server} is not connected.")
        fetch = Fetch(self._id("f"), server, label, "running")
        self._save(self._fetches, fetch)
        self._spawn(fetch.id, start(connection, fetch, lambda f: self._save(self._fetches, f)))
        return fetch.id

    # Skills ---------------------------------------------------------------------------------------------------

    def skill(self, server: str, uri: str) -> SkillInfo | None:
        view = self.server(server)
        return next((info for info in view.skills if info.uri == uri), None) if view else None

    def offered_skills(self) -> list[tuple[str, SkillInfo]]:
        """The skills that the model is told about with the next question."""
        return SkillTools(lambda: self._connections, self.shelf).told

    def set_skill(self, server: str, uri: str, on: bool) -> None:
        """Whether the model may use this skill. Off also ends what was allowed and loaded."""

        async def work() -> None:
            key = (server, uri)
            if on:
                self.shelf.off.discard(key)
            else:
                self.shelf.off.add(key)
                self.shelf.allowed.pop(key, None)
                self.shelf.held.pop(key, None)
            self._changed()

        self._loop.call(work())

    def find_skill(self, server: str, uri: str) -> str:
        """Ask the server for a skill by its address. When it has one, it joins the list."""
        return self._fetch(server, uri, lambda c, f, save: c.skill_entry(f, uri, save))

    def read_skill_file(self, server: str, uri: str, path: str) -> str:
        """Read one file of a skill for the person. This does not give it to the model."""
        info = self.skill(server, uri)
        file = skills.resolve(info, path) if info else None
        if info is None or file is None:
            raise Refused("The server does not list this file any more.")
        label = f"{skills.named(file.path)} of the skill {info.name}"
        return self._fetch(server, label, lambda c, f, save: c.skill_file(f, info, file, save))

    def answer(self, answer: Answer) -> bool:
        async def work() -> bool:
            return self._asks.answer(answer)

        return self._loop.call(work())

    # Chat -----------------------------------------------------------------------------------------------------

    def ask(self, question: str, choice: ModelChoice, attachment: Attachment | None = None) -> None:
        text = question
        if attachment:
            text = f"{question}\n\n{attachment.label} from the MCP server {attachment.server}:\n{attachment.text}"
        self._begin(question, [HumanMessage(text)], models.build(choice, self.rules), choice.key, attachment)

    def ask_prompt(self, fetch: Fetch, choice: ModelChoice) -> None:
        """Send a filled in prompt. It can have several messages, also from the assistant."""
        messages: list[BaseMessage] = []
        for role, block in fetch.messages:
            text = block.text or f"({block.kind})"
            messages.append(HumanMessage(text) if role == "user" else AIMessage(text))
        if not messages or not isinstance(messages[-1], HumanMessage):
            raise Refused("This prompt does not end with a question for the model.")
        question = "\n\n".join(b.text or f"({b.kind})" for role, b in fetch.messages if role == "user")
        self._begin(question, messages, models.build(choice, self.rules), choice.key)

    def ask_with(self, question: str, model: BaseChatModel) -> None:
        """For tests: ask with a given model."""
        self._begin(question, [HumanMessage(question)], model, None)

    def _begin(
        self,
        question: str,
        messages: list[BaseMessage],
        model: BaseChatModel,
        key: str | None,
        attachment: Attachment | None = None,
    ) -> None:
        if key:
            self._hidden.add(key)

        async def start() -> None:
            if self.answering:
                raise Refused("The last answer is not finished.")
            run = Run(self._id("t"), question, attachment)
            self._runs.append(run)
            self._turn = asyncio.create_task(self._answer(run, model, messages))
            self._changed()

        self._loop.call(start())

    async def _answer(self, run: Run, model: BaseChatModel, asked: list[BaseMessage]) -> None:
        def changed(event: Any) -> None:
            if isinstance(event, ToolCallChanged):
                self._calls[event.call.id] = event.call
            self._changed()

        tools = SkillTools(lambda: self._connections, self.shelf)
        taken = SKILL_TOOLS if tools.offered else frozenset()
        offered = agent.offer([self._connections[n] for n in self._order if n in self._connections], taken)
        trace = agent.Trace(run, offered, self._asks, lambda: self.policy, changed, tools)
        new: list[BaseMessage] = []
        end: RunFinished | RunFailed = RunFinished()
        try:
            await agent.answer(model, trace, offered, [*self._history, *asked], new)
        except asyncio.CancelledError:
            end = RunFinished(stopped=True)
        except Exception as error:  # there is no second try. The person decides.
            end = RunFailed(self._why(error))
        # What was said and done stays in the history, also after a stop, so the model knows about it.
        try:
            self._history += [*asked, *closed_history(new, trace.results, _unfinished(run, new))]
        except Exception as error:
            end = RunFailed(self._why(error))
        finally:  # whatever happens, a turn must end. The next question waits for it.
            run.add(end)
            self._changed()

    def _why(self, error: Exception) -> str:
        name = type(error).__name__
        if name == "GraphRecursionError":
            return f"Stopped after {agent.MAX_STEPS} steps without a final answer."
        text = redact(str(error) or explain(error)[1], [*self._hidden, *_env_keys()])
        return f"{name}: {text[:600]}"

    def stop(self) -> None:
        async def work() -> None:
            if self._turn and not self._turn.done():
                self._turn.cancel()

        self._loop.call(work())

    def clear(self) -> None:
        async def work() -> None:
            if self._turn and not self._turn.done():
                self._turn.cancel()
                await asyncio.wait({self._turn}, timeout=10)
            self._runs.clear()
            self._history.clear()
            self.shelf.new_chat()  # the model no longer has the skills, so they are asked for again
            self._changed()

        self._loop.call(work(), timeout=15)

    def export(self) -> str:
        """The session as JSON. Keys and tokens are not part of any of these types."""
        data = {
            "exported_at": datetime.now(UTC),
            "servers": [
                {
                    "server": v.server,
                    "status": v.status,
                    "protocol": v.protocol,
                    "tools": [t.name for t in v.tools],
                    "skills": [s.uri for s in v.skills],
                }
                for v in self.servers()
            ],
            # What came of a Stop arrives after the end of the turn. Only the table of calls has it.
            "chat": [replace(t, steps=tuple(self._calls.get(s.id, s) for s in t.steps)) for t in self.turns()],
            "manual_calls": [c for c in list(self._calls.values()) if c.caller == "person"],
        }
        text = json.dumps(data, indent=2, ensure_ascii=False, default=_plain)
        # In JSON some characters are written in another way, so look for that form too.
        # A result can itself hold JSON as text, so the form can be written that way twice.
        known = [k for k in [*self._hidden, *_env_keys()] if k]
        once = [json.dumps(k, ensure_ascii=False)[1:-1] for k in known]
        twice = [json.dumps(k, ensure_ascii=False)[1:-1] for k in once]
        return redact(text, [*twice, *once, *known])

    # Life -----------------------------------------------------------------------------------------------------

    def renew(self) -> None:
        self.renewed = time.monotonic()

    async def close(self) -> None:
        self.closed = True
        tasks = [t for t in [self._turn, *self._call_tasks.values()] if t and not t.done()]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.wait(tasks, timeout=5)
        await asyncio.gather(*(c.close() for c in self._connections.values()), return_exceptions=True)
        self._secrets.clear()
        self._hidden.clear()


def _unfinished(run: Run, new: list[BaseMessage]) -> str:
    """Text that was shown, but whose message never finished."""
    texts = run.view().texts
    finished = sum(isinstance(m, AIMessage) and bool(m.text.strip()) for m in new)
    return texts[-1] if len(texts) > finished else ""


def _env_keys() -> list[str]:
    import os

    return [os.environ.get(p.env, "") for p in models.PROVIDERS.values() if p.env]


def _plain(value: Any) -> Any:
    if isinstance(value, ContentBlock):
        shown = {"kind": value.kind, "text": value.text, "mime": value.mime, "uri": value.uri, "bytes": len(value.data)}
        return {k: v for k, v in shown.items() if v}
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, TaskInfo):
        value = replace(value, id="(hidden)")  # who knows the ID of a task can ask some servers for its result
    if hasattr(value, "__dataclass_fields__"):
        return {name: getattr(value, name) for name in value.__dataclass_fields__}
    return str(value)


class Runtime:
    """One for each process. It owns the loop and closes the workspaces that nobody looks at."""

    def __init__(self, rules: Rules, lease: float = LEASE, sweep: float = SWEEP) -> None:
        self.rules, self._lease, self._pause = rules, lease, sweep
        self.loop = Loop()
        self._table: dict[str, Workspace] = {}
        self._late: set[str] = set()
        self._sweeper = self.loop.submit(self._sweep_forever())

    def new_id(self) -> str:
        return secrets.token_urlsafe(24)

    def workspace(self, workspace_id: str) -> Workspace:
        """The workspace of this session. A new one when there is none, or when it was closed."""
        found = self._table.get(workspace_id)
        if found is None or found.closed:
            found = self._table[workspace_id] = Workspace(self.loop, self.rules)
        found.renew()
        return found

    def count(self) -> int:
        return len(self._table)

    async def _sweep_forever(self) -> None:
        while True:
            await asyncio.sleep(self._pause)
            try:
                await self.sweep()
            except Exception as error:
                log.error("Cleanup failed: %s", type(error).__name__)

    async def sweep(self) -> None:
        """Close a workspace that is late two times in a row. After sleep, a computer needs a moment to report."""
        now = time.monotonic()
        late = {key for key, space in list(self._table.items()) if now - space.renewed > self._lease}
        for key in late & self._late:
            space = self._table.pop(key, None)
            if space:
                await space.close()
        self._late = late

    def close(self) -> None:
        async def work() -> None:
            await asyncio.gather(*(space.close() for space in self._table.values()), return_exceptions=True)
            self._table.clear()

        self._sweeper.cancel()
        try:
            self.loop.call(work(), timeout=20)
        finally:
            self.loop.stop()
