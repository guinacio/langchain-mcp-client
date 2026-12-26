"""The LangChain agent for one turn. The only file that uses the beta module `langchain.mcp`."""

from __future__ import annotations

import asyncio
import itertools
import json
import re
import warnings
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, RemoveMessage, ToolMessage
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from mcp import types as mcp

from .asks import Asks
from .calls import Running
from .connections import Connection, explain
from .convert import expands_to_more
from .runs import Run
from .security import Refused, kind_of, must_ask, visible
from .skill_tools import NAMES as SKILL_TOOLS
from .skill_tools import SkillTools
from .types import (
    Ask,
    AskClosed,
    AskOpened,
    ContentBlock,
    ModelStep,
    ModelStepChanged,
    Policy,
    SkillInfo,
    TextDelta,
    ToolCall,
    ToolCallChanged,
)
from .types import ToolInfo as Info

with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # it says that the module is in beta
    from langchain.mcp import as_langchain_tool

MAX_STEPS = 60  # model and tool steps in one turn
MAX_TEXT = 100_000  # characters of one result, or of one error, that the model gets
MAX_PICTURES = 20_000_000  # characters of base64 in one result
_running: ContextVar[Running] = ContextVar("running")


@dataclass(frozen=True)
class Offered:
    """One tool of one server, and the name under which the model knows it."""

    alias: str
    connection: Connection
    info: Info


def offer(connections: list[Connection], taken: frozenset[str] = frozenset()) -> list[Offered]:
    """Give each tool a name that is unique and that every provider accepts. `taken` are names of this app."""
    pairs = [(c, t) for c in connections if c.view.status == "ready" for t in c.view.tools]
    names = [t.name for _, t in pairs]
    taken = set(taken)
    offered = []
    for connection, info in pairs:
        name = info.name if names.count(info.name) == 1 else f"{connection.view.server.name}__{info.name}"
        name = re.sub(r"[^A-Za-z0-9_-]", "_", name)[:60]
        if not re.match(r"[A-Za-z_]", name):
            name = f"t_{name}"[:60]
        alias, number = name, itertools.count(2)
        while alias in taken:
            alias = f"{name}_{next(number)}"
        taken.add(alias)
        offered.append(Offered(alias, connection, info))
    return offered


class _Recorder:
    """Stands in for the MCP client that `as_langchain_tool` calls, so that each call lands in the trace."""

    server_info = None

    def __init__(self, connection: Connection, update: Callable[[ToolCall], None]) -> None:
        self._connection, self._update = connection, update

    async def __aenter__(self) -> _Recorder:
        return self

    async def __aexit__(self, *_: object) -> None:
        return None

    async def call_tool(self, _name: str, _arguments: dict[str, Any], **_: Any) -> mcp.CallToolResult:
        running = _running.get()
        result = await self._connection.call(running, self._update)
        if result is None:
            return mcp.CallToolResult(
                content=_limited([_text(running.call.error or "The call failed.")]), is_error=True
            )
        structured = result.structured_content
        content = [_for_model(block) for block in result.content]
        if not content and structured is not None:  # the model reads only the content
            content = [_for_model(_text(json.dumps(structured, ensure_ascii=False)))]
        return mcp.CallToolResult(
            content=_limited(content), structured_content=structured, is_error=bool(result.is_error)
        )


def _text(text: str) -> mcp.TextContent:
    return mcp.TextContent(type="text", text=text)


def _for_model(block: Any) -> Any:
    """What the model gets. Links stay text, because a provider could fetch them."""
    if isinstance(block, mcp.ResourceLink):
        return _text(f"Link: {block.title or block.name} {block.uri}")
    if isinstance(block, mcp.AudioContent):
        return _text(f"(audio of type {block.mime_type}, shown to the person only)")
    if isinstance(block, mcp.EmbeddedResource):
        inner = block.resource
        if isinstance(inner, mcp.TextResourceContents):
            return _for_model(_text(inner.text))
        if not (inner.mime_type or "").startswith("image/"):
            return _text(f"(file {inner.uri} of type {inner.mime_type}, shown to the person only)")
    return block


def _limited(blocks: list[Any]) -> list[Any]:
    """Cut the result as a whole. A server can send any number of blocks."""
    kept: list[Any] = []
    text = pictures = 0
    for block in blocks:
        if isinstance(block, mcp.TextContent):
            room = MAX_TEXT - text
            text += len(block.text) + 1  # an empty block counts too
            if room > 0:
                kept.append(block if len(block.text) <= room else _text(block.text[:room]))
        else:
            data = getattr(block, "data", None) or getattr(getattr(block, "resource", None), "blob", "")
            pictures += len(data) + 1000
            if pictures <= MAX_PICTURES:
                kept.append(block)
    if text > MAX_TEXT + 1 or pictures > MAX_PICTURES:
        kept.append(_text(f"(cut: this result has {len(blocks)} parts and {text:,} characters of text)"))
    return kept


class Trace(AgentMiddleware):
    """Records each step, and asks the person before a call when the policy says so."""

    def __init__(
        self,
        run: Run,
        offered: list[Offered],
        asks: Asks,
        policy: Callable[[], Policy],
        changed: Callable[[Any], None],
        skills: SkillTools | None = None,
    ) -> None:
        super().__init__()
        self._run, self._asks, self._policy, self._changed = run, asks, policy, changed
        self.skills = skills
        # Only while a skill is on offer. Else a tool of a server may have one of these names.
        self._own = SKILL_TOOLS if skills and skills.offered else frozenset()
        self._offered = {o.alias: o for o in offered}
        self._numbers = itertools.count(1)
        self.step = ""
        self.results: dict[str, ToolMessage] = {}
        self._earlier: dict[str, list[asyncio.Event]] = {}  # for each call of this step, what it waits for
        self._ended: dict[str, asyncio.Event] = {}
        self._declined: set[str] = set()

    def add(self, event: Any) -> None:
        self._run.add(event)
        self._changed(event)

    def update(self, call: ToolCall) -> None:
        self.add(ToolCallChanged(call))

    def left_out(self, item: Offered, why: str) -> None:
        text = f"The model does not get this tool, because its input schema cannot be used. {why[:200]}"
        name = item.connection.view.server.name
        call_id, now = f"{self._run.id}-c{next(self._numbers)}", datetime.now(UTC)
        call = ToolCall(call_id, name, item.info.name, {}, "model", "error", now, kind_of(item.info))
        self.update(replace(call, error=text, duration_ms=0, offset_ms=self._run.clock.ms))

    async def awrap_model_call(self, request: Any, handler: Callable[[Any], Awaitable[Any]]) -> Any:
        clock = self._run.clock
        step = ModelStep(f"{self._run.id}-s{next(self._numbers)}", clock.ms, None)
        self.step = step.id
        self.add(ModelStepChanged(step))
        try:
            answer = await handler(request)
            for message in getattr(answer, "result", None) or []:
                if isinstance(message, AIMessage):
                    for call in [*message.tool_calls, *message.invalid_tool_calls]:
                        call["id"] = call["id"] or f"call_{uuid4().hex}"  # each result must name its call
                    self._line_up(message.tool_calls)
            return answer
        finally:
            self.add(ModelStepChanged(replace(step, duration_ms=clock.ms - step.offset_ms)))

    def _line_up(self, calls: list[Any]) -> None:
        """Decide which calls of one step wait for each other. The library starts all of them together.

        A server can hold state, such as an open page. So its calls run in the order of the model, also when a person
        first has to allow one of them. Calls that only read can run at the same time.
        """
        self._earlier, self._ended = {}, {}
        lines: dict[str, list[tuple[bool, asyncio.Event]]] = {}
        for call in calls:
            found = self._offered.get(call["name"])
            if found is None or call["id"] in self._ended:
                continue
            reads = kind_of(self._now(found) or found.info) == "read"
            line = lines.setdefault(found.connection.view.server.name, [])
            self._earlier[call["id"]] = [end for only_read, end in line if not (only_read and reads)]
            self._ended[call["id"]] = end = asyncio.Event()
            line.append((reads, end))

    async def awrap_tool_call(self, request: Any, handler: Callable[[Any], Awaitable[Any]]) -> Any:
        try:
            return self._keep(await self._run_call(request, handler))
        finally:
            if end := self._ended.get(request.tool_call["id"]):
                end.set()

    async def _run_call(self, request: Any, handler: Callable[[Any], Awaitable[Any]]) -> Any:
        wanted = request.tool_call
        if self.skills and wanted["name"] in self._own:
            return await self._read_skill(self.skills, wanted)
        found = self._offered.get(wanted["name"])
        call = ToolCall(
            id=f"{self._run.id}-c{next(self._numbers)}",
            server=found.connection.view.server.name if found else "",
            tool=found.info.name if found else wanted["name"],
            arguments=dict(wanted["args"]),
            caller="model",
            status="running",
            started_at=datetime.now(UTC),
            kind=kind_of(found.info) if found else "unmarked",
            offset_ms=self._run.clock.ms,
        )
        if found is None:
            text = "There is no tool with this name."
            self.update(replace(call, status="error", error=text, duration_ms=0))
            return ToolMessage(text, tool_call_id=wanted["id"], status="error")
        # The server can change its tools in the middle of a turn. The rule is about what the tool is now.
        info = self._now(found)
        if info and must_ask(info, self._policy()):
            ask = Ask(self._asks.new_id(), "approval", call.server, call.id, "", arguments=call.arguments, tool=info)
            allowed = await self._ask(replace(call, status="waiting", kind=kind_of(info)), ask)
            if not allowed:
                # Without "did not run", some models say that they did it.
                text = "The person declined this call, so it did not run and nothing was changed. "
                text += "Do not try it again unless they ask."
                return ToolMessage(text, tool_call_id=wanted["id"], status="error")
            call = replace(call, asked=True, kind=kind_of(info))
        if earlier := self._earlier.get(wanted["id"]):
            try:
                for end in earlier:
                    await end.wait()
            except asyncio.CancelledError:
                self.update(replace(call, status="cancelled", duration_ms=0))
                raise
            call = replace(call, started_at=datetime.now(UTC), offset_ms=self._run.clock.ms)
        if info is None or self._now(found) != info:
            text = "The server changed or removed this tool, so the call did not run."
            self.update(replace(call, status="error", error=text, duration_ms=0))
            return ToolMessage(text, tool_call_id=wanted["id"], status="error")
        token = _running.set(Running(call, turn_clock=self._run.clock))
        try:
            return await handler(request)
        finally:
            _running.reset(token)

    @staticmethod
    def _now(found: Offered) -> Info | None:
        return next((t for t in found.connection.view.tools if t.name == found.info.name), None)

    async def _read_skill(self, skills: SkillTools, wanted: Any) -> ToolMessage:
        """One of the two tools of this app. It reads a skill from the server, when the person allowed that skill."""
        arguments = dict(wanted["args"]) if isinstance(wanted["args"], dict) else {}
        server = visible(str(arguments.get("server", ""))[:60], lines=False)
        started = self._run.clock.ms
        call = ToolCall(
            id=f"{self._run.id}-c{next(self._numbers)}",
            server=server,
            tool=wanted["name"],
            arguments=arguments,
            caller="model",
            status="running",
            started_at=datetime.now(UTC),
            kind="read",
            offset_ms=started,
            host=True,
        )
        asked = False

        async def ask(name: str, info: SkillInfo) -> bool:
            nonlocal asked
            asked = True
            question = Ask(self._asks.new_id(), "skill", name, call.id, "", skill=info)
            allowed = await self._ask(replace(call, status="waiting"), question, last=False)
            if allowed:
                self.update(replace(call, asked=True))
            return allowed

        self.update(call)
        try:
            text = await skills.run(wanted["name"], arguments, ask)
        except Refused as error:
            status = "declined" if asked and call.id in self._declined else "error"
            took = 0 if status == "declined" else self._run.clock.ms - started
            self.update(replace(call, status=status, error=str(error), asked=asked, duration_ms=took))
            return ToolMessage(str(error), tool_call_id=wanted["id"], status="error")
        except asyncio.CancelledError:
            self.update(replace(call, status="cancelled", asked=asked, duration_ms=0))
            raise
        except Exception as error:  # the server did not answer, or the connection ended
            text = "The skill could not be read."  # no text of the server here. It is not part of the skill.
            seen = f"{text} {visible(explain(error)[1][:300], lines=False)}"
            took = self._run.clock.ms - started
            self.update(replace(call, status="error", error=seen, asked=asked, duration_ms=took))
            return ToolMessage(text, tool_call_id=wanted["id"], status="error")
        took = self._run.clock.ms - started
        self.update(replace(call, status="done", asked=asked, duration_ms=took, content=(ContentBlock("text", text),)))
        return ToolMessage(text, tool_call_id=wanted["id"])

    async def _ask(self, call: ToolCall, ask: Ask, last: bool = True) -> bool:
        """Put a question to the person. With `last`, a "no" is the end of the call."""
        self.update(call)
        self.add(AskOpened(ask))
        try:
            with self._run.clock.paused():
                answer = await self._asks.ask(ask)
        except BaseException:
            self.update(replace(call, status="cancelled", duration_ms=0))
            raise
        finally:
            self.add(AskClosed(ask.id))
        if answer.action != "accept":
            self._declined.add(call.id)
            if last:
                self.update(replace(call, status="declined", asked=True, duration_ms=0))
        return answer.action == "accept"

    def _keep(self, message: Any) -> Any:
        if isinstance(message, ToolMessage):
            self.results[message.tool_call_id] = message
        return message


async def _tools(offered: list[Offered], trace: Trace) -> list[BaseTool]:
    """The tools for the model. One that cannot be described to it is left out, and the trace says so."""
    tools = []
    for item in offered:
        if expands_to_more(item.info.input_schema):
            trace.left_out(item, "It is too large.")
            continue
        raw = mcp.Tool(name=item.info.name, description=item.info.description, input_schema=item.info.input_schema)
        tool = await as_langchain_tool(raw, _Recorder(item.connection, trace.update))  # type: ignore[arg-type]
        try:
            convert_to_openai_tool(tool)
        except Exception as error:
            trace.left_out(item, f"{type(error).__name__}: {error}")
            continue
        tools.append(tool.model_copy(update={"name": item.alias}))
    return tools


async def answer(
    model: BaseChatModel, trace: Trace, offered: list[Offered], messages: list[BaseMessage], new: list[BaseMessage]
) -> None:
    """Run one turn. Finished messages are added to `new` as they arrive, so they survive a stop or a failure."""
    tools = await _tools(offered, trace)
    extra = trace.skills.tools() if trace.skills else []
    # Without skills there is no system message, so a chat is the same as before.
    prompt = trace.skills.system_prompt if trace.skills and extra else None
    agent = create_agent(model, [*tools, *extra], system_prompt=prompt or None, middleware=[trace])
    streamed: set[str] = set()
    last: AIMessage | None = None
    stream = agent.astream(
        {"messages": messages}, stream_mode=["messages", "updates"], config={"recursion_limit": MAX_STEPS}
    )
    async for mode, data in stream:
        if mode == "messages":
            chunk = data[0]
            if isinstance(chunk, AIMessageChunk) and (text := chunk.text):
                streamed.add(trace.step)
                trace.add(TextDelta(trace.step, text))
            continue
        for update in data.values():
            found = (update or {}).get("messages", []) if isinstance(update, dict) else []
            if any(isinstance(m, RemoveMessage) for m in found):
                # LangChain repaired the conversation and sends all of it again. Only the added answers are new.
                known = {m.tool_call_id for m in [*messages, *new] if isinstance(m, ToolMessage)}
                found = [m for m in found if isinstance(m, ToolMessage) and m.tool_call_id not in known]
            for message in found:
                new.append(message)
                if isinstance(message, AIMessage):
                    last = message
                    if message.text and trace.step not in streamed:  # a model that does not stream
                        trace.add(TextDelta(trace.step, message.text))
    if last is not None and last.invalid_tool_calls and not last.tool_calls:
        raise ValueError("The model sent a tool call that is not valid JSON.")
