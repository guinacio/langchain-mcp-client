"""The only place that shows what servers and models wrote.

Everything goes into `Node` elements as text. The one exception is the answer of a model. It is Markdown, see `answer`.
"""

from __future__ import annotations

import base64
import json
import re
from typing import Any

from .security import command_line, kind_of, visible
from .types import (
    Ask,
    Attachment,
    ContentBlock,
    Fetch,
    HttpServer,
    ModelStep,
    PromptInfo,
    ResourceInfo,
    ServerView,
    StdioServer,
    TaskInfo,
    ToolCall,
    ToolInfo,
    ToolKind,
    TurnView,
)
from .ui.view import Node, button, h, icon

KIND: dict[ToolKind, tuple[str, str]] = {  # label, icon
    "read": ("Read only", "read"),
    "write": ("Changes data", "write"),
    "destroy": ("Destructive", "destroy"),
    "unmarked": ("Not marked", "write"),
}
STATUS = {
    "waiting": "Waiting",
    "running": "Running",
    "done": "Done",
    "error": "Error",
    "declined": "Declined",
    "cancelled": "Stopped",
}
CONNECTION = {
    "connecting": "Connecting",
    "ready": "Connected",
    "needs_sign_in": "Not signed in",
    "failed": "Failed",
    "closed": "Not connected",
}
TASKS_SINCE = "2026-07-28"  # the first protocol version with tasks
ICONS = ("library", "docs", "tickets", "notes", "server", "box")
MAX_TEXT = 20_000  # characters of one text on the page. The download has all of it.
MAX_ROWS, MAX_COLUMNS = 50, 12
MAX_IMAGE = 5 * 1024 * 1024
IMAGES = {"image/png": b"\x89PNG", "image/jpeg": b"\xff\xd8\xff", "image/gif": b"GIF8", "image/webp": b"RIFF"}


# Text ---------------------------------------------------------------------------------------------------------


def answer(text: str) -> str:
    """The answer of a model, for `st.markdown`. An image becomes a link, because loading it could leak data."""
    # A "!" that already has an uneven number of backslashes before it is only a character.
    return re.sub(r"(?<!\\)((?:\\\\)*)!(?=\[)", r"\1\\!", text)


def plain(text: str) -> str:
    """Text for a place where Streamlit reads Markdown, such as the label of a field."""
    text = " ".join(text.split())
    # A "_" inside a word has no meaning in Markdown. A screen reader would read the backslash.
    return re.sub(r"([\\`*{}\[\]()<>#+\-.!|~$:&@/]|(?<![A-Za-z0-9])_|_(?![A-Za-z0-9]))", r"\\\1", text)


def command(server: StdioServer) -> str:
    """The whole command on one line, with every hidden character shown."""
    return visible(command_line(server), lines=False)


def clip(text: str, limit: int = MAX_TEXT) -> str:
    return text if len(text) <= limit else f"{text[:limit]}\n(cut, {len(text):,} characters in total)"


def seconds(ms: int | None) -> str:
    return "" if ms is None else f"{ms / 1000:.2f} s"


def many(number: int, word: str) -> str:
    return f"{number} {word}" if number == 1 else f"{number} {word}s"


def as_json(value: Any) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False, default=str)


# Servers ------------------------------------------------------------------------------------------------------


def hue(view: ServerView | None) -> str:
    return f"s-{view.hue % len(ICONS)}" if view else "s-other"


def tile(view: ServerView | None, *extra: Any) -> Node:
    return h("span", {"class": f"tile {hue(view)}"}, icon(ICONS[view.hue % len(ICONS)] if view else "tools"), *extra)


def transport(view: ServerView) -> str:
    return "http" if isinstance(view.server, HttpServer) else "stdio"


def server_row(view: ServerView, selected: bool) -> Node:
    name = view.server.name
    last: Any = many(len(view.tools), "tool")
    if view.status == "needs_sign_in":
        last = button("chip", ["sign_in", name], "Sign in")
    elif view.status == "failed":
        last = button("chip bad", ["server", name], "Failed")
    elif view.status == "connecting":
        last = "Starting"
    elif view.status == "closed":
        last = button("chip plain", ["connect", name], "Start")
    dot = h("i", {"class": f"dot {view.status}", "title": CONNECTION[view.status]})
    row = button(
        "server", ["server", name], tile(view, dot), h("b", {"title": name}, name), **{"aria-pressed": selected}
    )
    return h(
        "li",
        {"class": "here" if selected else None},
        row,
        h("code", {}, transport(view)),
        h("span", {"class": "n"}, last),
    )


def tool_mark(kind: ToolKind, label: bool = True) -> Node | None:
    text, picture = KIND[kind]
    return h("span", {"class": f"k {kind}", "title": text}, icon(picture), text if label else None)


# Values -------------------------------------------------------------------------------------------------------


def cell(value: Any) -> Any:
    if isinstance(value, bool):
        return h("span", {"class": f"bool {str(value).lower()}"}, "Yes" if value else "No")
    if value is None:
        return h("span", {"class": "quiet"}, "null")
    if isinstance(value, dict | list):
        return clip(json.dumps(value, ensure_ascii=False, default=str), 200)
    return clip(str(value), 500)


def fields(values: dict[str, Any]) -> Node:
    rows = tuple(h("div", {}, h("dt", {}, key), h("dd", {}, cell(value))) for key, value in values.items())
    return h("dl", {"class": "fields"}, rows) if rows else h("p", {"class": "quiet"}, "None")


def rows_in(value: Any) -> list[dict[str, Any]] | None:
    """A list of records: the value itself, or the only list in it."""
    if isinstance(value, dict):
        lists = [v for v in value.values() if isinstance(v, list)]
        value = lists[0] if len(lists) == 1 and len(value) <= 3 else None
    if isinstance(value, list) and value and all(isinstance(row, dict) and row for row in value):
        return value
    return None


def table(rows: list[dict[str, Any]]) -> Node:
    columns = list(dict.fromkeys(key for row in rows[:MAX_ROWS] for key in row))[:MAX_COLUMNS]

    def kind(key: str) -> str:
        found = [row[key] for row in rows[:MAX_ROWS] if row.get(key) is not None]
        number = found and all(isinstance(v, int | float) and not isinstance(v, bool) for v in found)
        return "num" if number else "txt"

    kinds = {key: kind(key) for key in columns}
    head = tuple(h("th", {"class": kinds[key]}, key) for key in columns)
    body = tuple(
        h(
            "tr",
            {},
            tuple(
                h("td", {"class": kinds[key] + (" long" if " " in str(row.get(key, "")) else "")}, cell(row[key]))
                if key in row
                else h("td", {})
                for key in columns
            ),
        )
        for row in rows[:MAX_ROWS]
    )
    shown = h("div", {"class": "scroll"}, h("table", {}, h("thead", {}, h("tr", {}, head)), h("tbody", {}, body)))
    if len(rows) <= MAX_ROWS:
        return shown
    return h("div", {}, shown, h("p", {"class": "quiet"}, f"The first {MAX_ROWS} of {len(rows)} rows."))


def code(value: Any) -> Node:
    """JSON with the names in color."""
    text = clip(as_json(value))
    parts: list[Any] = []
    at = 0
    for found in re.finditer(r'^( *)("(?:[^"\\]|\\.)*")(?=: )', text, re.MULTILINE):
        parts += [text[at : found.start(2)], h("b", {}, found[2])]
        at = found.end(2)
    return h("pre", {"class": "code"}, tuple(parts), text[at:])


def value(data: Any) -> Node:
    """Any JSON value, in the simplest form that fits."""
    if rows := rows_in(data):
        return table(rows)
    if (
        isinstance(data, dict)
        and data
        and len(data) <= 20
        and not any(isinstance(v, dict | list) for v in data.values())
    ):
        return fields(data)
    if isinstance(data, str | int | float | bool):
        return block(ContentBlock("text", text=str(data)))
    return code(data)


def block(item: ContentBlock) -> Node:
    size = f"{len(item.data):,} bytes"
    if item.kind == "text":
        return (
            h("pre", {"class": "text"}, clip(item.text)) if item.text else h("p", {"class": "quiet"}, "An empty text")
        )
    if item.kind == "image":
        mark = IMAGES.get(item.mime or "")
        if mark and item.data.startswith(mark) and len(item.data) <= MAX_IMAGE:
            source = f"data:{item.mime};base64,{base64.b64encode(item.data).decode()}"
            return h("img", {"src": source, "alt": "Image from the server"})
        return h(
            "p", {"class": "quiet"}, f"An image that is not shown ({item.mime}, {size}). You can download the result."
        )
    if item.kind == "link":
        return h("dl", {"class": "fields"}, h("div", {}, h("dt", {}, item.text or "link"), h("dd", {}, item.uri)))
    return h(
        "p",
        {"class": "quiet"},
        f"{item.kind.capitalize()} ({item.mime or 'no type'}, {size}). You can download the result.",
    )


def result(call: ToolCall) -> Node:
    """What a call returned. The text is left out when it only repeats the structured result."""
    if call.status in {"waiting", "running"}:
        return h("p", {"class": "quiet"}, call.progress or "Nothing yet. The tool has not finished.")
    parts: list[Node] = []
    if call.error:
        parts.append(h("pre", {"class": "text bad"}, clip(call.error)))
    data = unwrapped(call)
    if data is not None:
        parts.append(value(data))
    for item in call.content:
        if item.kind == "text" and (call.error or (data is not None and _repeats(item.text, call.structured))):
            continue
        parts.append(block(item))
    if not parts:
        parts.append(h("p", {"class": "quiet"}, "No result." if call.status != "done" else "The result is empty."))
    if call.task and call.task.note:
        parts.append(h("p", {"class": "quiet"}, call.task.note))
    return h("div", {"class": "result"}, tuple(parts))


def unwrapped(call: ToolCall) -> Any:
    """Some servers wrap a plain value as {"result": value}."""
    data = call.structured
    return data["result"] if isinstance(data, dict) and list(data) == ["result"] else data


def _repeats(text: str, structured: Any) -> bool:
    try:
        said = json.loads(text)
    except (ValueError, RecursionError):
        said = text
    return said == structured or (isinstance(structured, dict) and said in list(structured.values()))


def summary(call: ToolCall) -> str:
    """A few words about the result. Only what can be read from the result itself."""
    if call.status != "done":
        return "" if call.status == "waiting" else STATUS[call.status]
    if call.host:
        return "Loaded" if call.tool == "read_skill" else "Read"
    data = unwrapped(call)
    if rows := rows_in(data):
        return many(len(rows), "item")
    if isinstance(data, dict | list):
        first = next((v for v in data.values() if isinstance(v, list)), None) if isinstance(data, dict) else data
        return many(len(first), "item") if first is not None else many(len(data), "field")
    kinds = [b.kind for b in call.content]
    return "Empty" if not kinds else kinds[0].capitalize() if len(kinds) == 1 else f"{len(kinds)} parts"


def request(call: ToolCall) -> dict[str, Any]:
    if call.host:  # no tools/call went to the server. The app read the files of the skill with resources/read.
        return {"tool of this app": call.tool, "arguments": call.arguments}
    return {"method": "tools/call", "params": {"name": call.tool, "arguments": call.arguments}}


def about_task(task: TaskInfo) -> dict[str, Any]:
    """The task as the server describes it, and the messages about it. Equal answers in a row are one line."""
    said = [f"{s.method}: {s.answer}" + (f" ({s.times} times)" if s.times > 1 else "") for s in task.steps]
    shown = {"taskId": visible(task.id, lines=False), "status": task.status, "statusMessage": task.message}
    return {k: v for k, v in shown.items() if v} | {"messages": said}


def response(call: ToolCall, full: bool = False) -> dict[str, Any]:
    """The result as the protocol has it. Bytes are only counted, except in the download."""

    def one(item: ContentBlock) -> dict[str, Any]:
        data = base64.b64encode(item.data).decode() if full else f"({len(item.data):,} bytes)"
        found = {"type": item.kind, "text": item.text, "uri": item.uri, "mimeType": item.mime}
        return {k: v for k, v in found.items() if v} | ({"data": data} if item.data else {})

    found: dict[str, Any] = {"content": [one(b) for b in call.content], "isError": call.status == "error"}
    if call.structured is not None:
        found["structuredContent"] = call.structured
    if call.error and not call.content:
        found["error"] = call.error
    return found


# The trace of a turn ------------------------------------------------------------------------------------------


def question(turn: TurnView) -> Node:
    added = h("small", {}, f"With {turn.attachment.label}") if turn.attachment else None
    return h("div", {"class": "ask"}, h("p", {}, clip(turn.question, 4000), added))


def trace(
    turn: TurnView, servers: dict[str, ServerView], selected: str | None, asking: frozenset[str] = frozenset()
) -> Node | None:
    """One row for each step, on one time axis. The bars of a tool have the color of its server.

    `asking` has the calls whose server waits for an answer of the person.
    """
    if not any(isinstance(s, ToolCall) for s in turn.steps):
        return None
    ends = [s.offset_ms + (s.duration_ms or 0) for s in turn.steps]
    running = any(s.duration_ms is None for s in turn.steps)
    total = max([*ends, turn.elapsed_ms if running else 0, 400])
    if any(isinstance(s, ToolCall) and s.status == "waiting" for s in turn.steps):
        total = round(total * 1.3)  # room for the bar that waits

    def bar(step: ModelStep | ToolCall, look: str) -> Node:
        end = total if step.duration_ms is None else step.offset_ms + step.duration_ms
        size = {"left": 100 * step.offset_ms / total, "width": 100 * (end - step.offset_ms) / total}
        return h("span", {"class": "track"}, h("span", {"class": f"bar {look}", "size": size}))

    rows: list[Node] = []
    for step in turn.steps:
        if isinstance(step, ModelStep):
            time = h("span", {"class": "t"}, seconds(step.duration_ms))
            rows.append(
                h(
                    "div",
                    {"class": "step model"},
                    h("span", {"class": "name"}, "Model"),
                    bar(step, "model"),
                    time,
                    h("span"),
                )
            )
            continue
        view = servers.get(step.server)
        mark = tool_mark(step.kind, label=False) if step.kind != "read" else None
        time = seconds(step.duration_ms)
        if step.status in {"waiting", "running", "declined"}:
            time = STATUS["waiting" if step.id in asking else step.status]
        said = step.progress if step.status == "running" else summary(step) if step.status != "declined" else ""
        rows.append(
            button(
                f"step call {step.status}",
                ["call", step.id],
                h("span", {"class": "name"}, tile(view), h("code", {"title": step.tool}, step.tool), mark),
                bar(step, f"{step.status} {hue(view)}"),
                h("span", {"class": "t"}, time),
                h("span", {"class": "go"}, h("span", {"title": said or None}, said or ""), icon("chevron")),
                **{"aria-pressed": str(step.id == selected).lower()},
            )
        )
    every = next(s for s in (1, 2, 5, 10, 20, 30, 60, 120, 300, 600, 3600) if total / 1000 / s <= 6 or s == 3600)
    ticks = tuple(
        h("span", {"size": {"left": 100_000 * s / total}}, f"{s} s")
        for s in range(0, total // 1000 + 1, every)
        if s * 1000 < total * 0.97
    )
    axis = h("div", {"class": "step axis"}, h("span"), h("span", {"class": "track"}, ticks), h("span"), h("span"))
    return h("div", {"class": "trace", "size": {"second": 100_000 * every / total}}, axis, tuple(rows))


# Questions for the person -------------------------------------------------------------------------------------


def approval(ask: Ask, view: ServerView | None) -> Node:
    tool = ask.tool or ToolInfo("", "", "", {})
    kind = kind_of(tool)
    return h(
        "section",
        {"class": "decide", "focus": ask.id},
        h(
            "header",
            {},
            tile(view),
            h(
                "div",
                {},
                h("h3", {}, f"{clip(tool.title, 80)}?"),
                h("p", {}, h("code", {}, visible(tool.name)), f" on {ask.server}. {clip(tool.description, 300)}"),
            ),
            h("span", {"class": f"chip {'bad' if kind == 'destroy' else ''}"}, icon(KIND[kind][1]), KIND[kind][0]),
        ),
        whole(ask.arguments or {}),
        h(
            "footer",
            {},
            button("btn primary", ["answer", ask.id, "accept"], "Allow once"),
            button("btn", ["answer", ask.id, "decline"], "Decline"),
            button("link", ["call", ask.call_id], "Full details") if ask.call_id else None,
        ),
    )


def whole(arguments: dict[str, Any]) -> Node:
    """The arguments for a decision. Nothing is cut, because a person must see all of it."""

    def one(value: Any) -> str:
        return visible(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str))

    if not arguments:
        return h("p", {"class": "quiet"}, "Without arguments")
    texts = [(visible(key), one(value)) for key, value in arguments.items()]
    rows = tuple(h("div", {}, h("dt", {}, key), h("dd", {}, _gaps(text))) for key, text in texts)
    lines = sum(text.count("\n") + 1 for _, text in texts)
    size = sum(len(key) + len(text) for key, text in texts)
    note = None
    if lines > LONG_LINES or size > LONG_TEXT:
        about = f"This is long: {many(lines, 'line')}, {size:,} characters. The buttons are below the end of it."
        note = h("p", {"class": "long-note"}, icon("destroy"), about)
    return h("div", {}, note, h("dl", {"class": "fields"}, rows))


LONG_LINES, LONG_TEXT = 12, 800  # from here on, a question says how long its arguments are
_GAP = re.compile(r"^(?:[ \t]*\n){3,}|[ \t]{40,}", re.MULTILINE)


def _gaps(text: str) -> tuple[Node | str, ...]:
    """Say how long an empty stretch is, instead of showing it. What comes after it could be missed."""
    parts: list[Node | str] = []
    end = 0
    for found in _GAP.finditer(text):
        lines = found[0].count("\n")
        parts += [text[end : found.start()]] if found.start() > end else []
        parts.append(h("i", {"class": "gap"}, f"{lines} empty lines" if lines else f"{len(found[0])} spaces"))
        end = found.end()
        if lines and end < len(text):
            parts.append("\n")
    return (*parts, text[end:]) if end < len(text) or not parts else tuple(parts)


def _address(ask: Ask) -> tuple[Node, Node]:
    """The full address that a button opens, with the host in bold."""
    shown = visible(ask.url or "")
    found = re.match(r"(https?://)([^/?#]*)(.*)", shown, re.DOTALL | re.IGNORECASE)
    start, host, rest = found.groups() if found else ("", shown, "")
    return (
        h("p", {"class": "line"}, start, h("b", {}, host), rest),
        h("p", {"class": "quiet"}, "Check the name in bold. The page opens in a new tab."),
    )


def visit(ask: Ask, view: ServerView | None) -> Node:
    """A page that a server wants the person to open. The app shows the full address and never opens it."""
    sign_in = ask.kind == "sign_in"
    opened = None if sign_in else ["answer", ask.id, "accept"]
    return h(
        "section",
        {"class": "decide", "focus": ask.id},
        h(
            "header",
            {},
            tile(view),
            h("div", {}, h("h3", {}, "Sign in?" if sign_in else "Open a page?"), h("p", {}, clip(ask.message, 1000))),
        ),
        *_address(ask),
        h(
            "footer",
            {},
            h("a", {"class": "btn primary", "href": ask.url or "", "act": opened}, "Open page"),
            button("btn", ["answer", ask.id, "cancel" if sign_in else "decline"], "Cancel" if sign_in else "Decline"),
        ),
    )


def asks_form(ask: Ask, view: ServerView | None) -> Node:
    """The head of a form that a server sent. The fields below it are Streamlit widgets."""
    return h(
        "div",
        {"class": "head", "focus": ask.id},
        tile(view),
        h("div", {}, h("h3", {}, f"{ask.server} asks"), h("p", {"class": "say"}, clip(ask.message, 2000))),
    )


# The side panel -----------------------------------------------------------------------------------------------


def facts(values: dict[str, str], status: str) -> Node:
    cells = tuple(
        h(
            "div",
            {"class": status if key == "Status" else "free" if key == "Server" else None},
            h("dt", {}, key),
            h("dd", {"title": text}, text),
        )
        for key, text in values.items()
    )
    return h("dl", {"class": "facts"}, cells)


def why(call: ToolCall, kind_label: str) -> str:
    ran = _why(call, kind_label)
    return f"{ran}. The server runs it as a task" if call.task and call.status == "running" else ran


def _why(call: ToolCall, kind_label: str) -> str:
    if call.caller == "person":
        return "You ran it from Tools"
    if call.host:
        about = "A tool of this app. It reads a skill from the server"
        if call.status == "waiting":
            return f"{about}, so it needs your answer"
        if call.asked:
            return f"{about}. You {'declined' if call.status == 'declined' else 'allowed'} the skill"
        return f"{about}. You allowed the skill before" if call.status == "done" else about
    if call.status == "waiting":
        return f"{kind_label}, so it needs your answer"
    if call.asked:
        return "You declined this call" if call.status == "declined" else "You allowed this call"
    if call.status == "cancelled":
        return "You stopped the turn"
    return "Read only, so it ran without asking" if call.kind == "read" else "It ran without asking"


def call_panel(call: ToolCall, view: ServerView | None, tab: str, asking: bool = False) -> Node:
    status = "waiting" if asking else call.status
    label = KIND[call.kind][0]
    if tab == "task" and call.task is None:
        tab = "request"

    def tab_button(name: str, title: str) -> Node:
        return button("", ["tab", name], title, role="tab", **{"aria-selected": str(tab == name).lower()})

    check = None
    if call.schema_ok is False:
        check = h(
            "p",
            {"class": "warn"},
            icon("destroy"),
            f"Does not match the output schema. {clip(call.schema_error or '', 300)}",
        )
    return h(
        "aside",
        {"aria-label": "Tool call details"},
        h(
            "header",
            {},
            tile(view),
            h("div", {}, h("h2", {}, h("code", {}, call.tool)), h("p", {}, why(call, label))),
            button("close", ["close"], icon("x"), **{"aria-label": "Close"}),
        ),
        facts(
            {
                "Status": STATUS[status],
                "Time": seconds(call.duration_ms) or "-",
                "Server": call.server or "-",
                "Kind": "Reads a skill" if call.host else label,
            },
            status,
        ),
        h("h3", {}, "Arguments"),
        whole(call.arguments),
        h("h3", {}, "Result"),
        check,
        result(call),
        h(
            "div",
            {"class": "seg", "role": "tablist"},
            tab_button("request", "Request"),
            tab_button("response", "Response"),
            tab_button("task", "Task") if call.task else None,
        ),
        code(
            about_task(call.task) if tab == "task" and call.task else (request if tab == "request" else response)(call)
        ),
        button("btn primary", ["use", call.id], icon("use"), "Use in chat")
        if call.caller == "person" and call.status == "done"
        else None,
    )


def _tasks(view: ServerView) -> str:
    """Whether a tool can run as a task on this connection."""
    if view.has_tasks:
        return "Yes"
    old = view.protocol is not None and view.protocol < TASKS_SINCE
    return f"No, they need protocol {TASKS_SINCE}" if old else "No"


def server_panel(view: ServerView, sign_in: Ask | None = None) -> Node:
    server = view.server
    name = server.name
    if isinstance(server, HttpServer):
        signs = {
            "none": "Nothing",
            "bearer": "Bearer token",
            "header": f"Header {server.header_name}",
            "oauth": "OAuth",
        }
        about = {"Address": server.url, "Sign in with": signs[server.auth]}
        if server.client_id:
            about["Client ID"] = server.client_id
    else:
        about = {"Command": command(server)}
        if server.env_names:
            about["Variables"] = ", ".join(server.env_names)
        if server.cwd:
            about["Folder"] = server.cwd
    on = view.status in {"ready", "connecting", "needs_sign_in"}
    return h(
        "aside",
        {"aria-label": "Server details"},
        h(
            "header",
            {},
            tile(view),
            h("div", {}, h("h2", {}, name), h("p", {}, "The example server" if view.example else "MCP server")),
            button("close", ["close"], icon("x"), **{"aria-label": "Close"}),
        ),
        facts(
            {
                "Status": CONNECTION[view.status],
                "Transport": transport(view),
                "Protocol": view.protocol or "-",
            },
            view.status,
        ),
        h("pre", {"class": "text bad"}, clip(view.error, 2000)) if view.error else None,
        *(_address(sign_in) if sign_in else ()),
        h("a", {"class": "btn primary", "href": sign_in.url}, "Open sign-in page") if sign_in else None,
        button("btn primary", ["edit", name], "Sign in") if view.status == "needs_sign_in" and not sign_in else None,
        h("h3", {}, "Settings"),
        fields(about),
        h("h3", {}, "Offers"),
        fields(
            {
                "Tools": len(view.tools),
                "Resources": len(view.resources),
                "Prompts": len(view.prompts),
                "Tasks": _tasks(view),
            }
        ),
        (h("h3", {}, "Log"), h("pre", {"class": "code"}, clip(view.log, 4000))) if view.log else None,
        h(
            "footer",
            {},
            button("btn", ["refresh", name], "Refresh lists") if view.status == "ready" else None,
            button("btn", ["disconnect", name], "Disconnect")
            if on
            else button("btn primary", ["connect", name], "Connect"),
            button("btn", ["edit", name], "Edit") if not view.example else None,
            button("btn bad", ["remove", name], "Remove"),
        ),
    )


# Tools, resources and prompts ---------------------------------------------------------------------------------


def tool_list(servers: list[ServerView], needle: str, selected: tuple[str, str] | None) -> Node:
    sections = []
    for view in servers:
        items = [t for t in view.tools if needle in f"{t.title} {t.name}".lower()]
        rows = []
        for tool in items:
            kind = kind_of(tool)
            here = "true" if selected == (view.server.name, tool.name) else None
            rows.append(
                button(
                    "",
                    ["tool", view.server.name, tool.name],
                    h("code", {}, tool.name),
                    tool_mark(kind) if kind in {"write", "destroy"} else None,
                    title=f"{tool.name}\n{clip(tool.description, 300)}",
                    **{"aria-current": here},
                )
            )
        head = h(
            "h3",
            {},
            tile(view),
            h("em", {"title": view.server.name}, view.server.name),
            h("span", {"class": "n"}, len(items)),
        )
        sections.append(h("section", {}, head, tuple(rows) or h("p", {"class": "quiet"}, "No match")))
    return h("div", {"class": "list"}, tuple(sections))


def tool_head(tool: ToolInfo, view: ServerView) -> Node:
    ui = (
        h("p", {"class": "quiet"}, "This tool also has its own page (MCP Apps). This app does not show it.")
        if tool.has_ui
        else None
    )
    return h(
        "div",
        {"class": "head"},
        tile(view),
        h("div", {}, h("h1", {}, h("code", {}, tool.name)), h("p", {}, clip(tool.description, 2000)), ui),
        tool_mark(kind_of(tool)),
    )


def outcome(call: ToolCall, asking: bool = False) -> Node:
    """The result card on the Tools page."""
    time = seconds(call.duration_ms) if call.status != "declined" else ""
    if call.status == "done":
        if call.schema_ok:
            note = h("span", {"class": "ok"}, icon("check"), f"{time}, matches the output schema")
        elif call.schema_ok is False:
            note = h("span", {"class": "ok wrong"}, icon("destroy"), f"{time}, does not match the output schema")
        else:
            note = h("span", {"class": "ok"}, icon("check"), time)
        title = summary(call)
    else:
        running = "Running as a task" if call.task else STATUS["running"]
        title = "Waiting for your answer" if asking else running if call.status == "running" else STATUS[call.status]
        note = h("span", {"class": "ok still"}, call.progress or time)
    use = button("btn soft", ["use", call.id], icon("use"), "Use in chat") if call.status == "done" else None
    stop = button("btn", ["cancel", call.id], "Stop") if call.status == "running" else None
    details = button("btn", ["call", call.id], icon("panel"), "Details")
    body = result(call) if call.status not in {"waiting", "running"} else None
    return h(
        "section", {"class": f"out {call.status}"}, h("header", {}, h("h2", {}, title), note, stop, details, use), body
    )


def resource_list(servers: list[ServerView], selected: tuple[str, str] | None) -> Node:
    return _catalogue(
        servers, "resource", lambda v: [(r.uri, r.name, _resource_note(r)) for r in v.resources], selected
    )


def _resource_note(item: ResourceInfo) -> str:
    return "Template" if item.template else item.mime or ""


def prompt_list(servers: list[ServerView], selected: tuple[str, str] | None) -> Node:
    def note(item: PromptInfo) -> str:
        needs = [a.name for a in item.arguments if a.required]
        return f"Needs {', '.join(needs)}" if needs else ""

    return _catalogue(servers, "prompt", lambda v: [(p.name, p.title, note(p)) for p in v.prompts], selected)


def _catalogue(servers: list[ServerView], verb: str, items: Any, selected: tuple[str, str] | None) -> Node:
    sections = []
    for view in servers:
        found = items(view)
        if not found:
            continue
        rows = tuple(
            button(
                "two",
                [verb, view.server.name, key],
                h("span", {}, h("b", {}, clip(title, 100)), h("small", {}, clip(note, 80))),
                h("code", {}, key),
                title=key,
                **{"aria-current": "true" if selected == (view.server.name, key) else None},
            )
            for key, title, note in found
        )
        head = h("h3", {}, tile(view), h("em", {}, view.server.name), h("span", {"class": "n"}, len(found)))
        sections.append(h("section", {}, head, rows))
    return h("div", {"class": "list"}, tuple(sections))


def item_head(view: ServerView, title: str, key: str, description: str) -> Node:
    return h(
        "div",
        {"class": "head"},
        tile(view),
        h(
            "div",
            {},
            h("h1", {}, clip(title, 200)),
            h("p", {}, h("code", {}, key)),
            h("p", {}, clip(description, 2000)),
        ),
    )


def fetched(fetch: Fetch, prompt: bool) -> Node:
    """The content of a resource, or the messages of a prompt."""
    if fetch.status == "running":
        return h("section", {"class": "out"}, h("header", {}, h("h2", {}, "Running")))
    if fetch.status == "error":
        title, body = "Error", (h("pre", {"class": "text bad"}, clip(fetch.error or "")),)
    elif prompt:
        title = many(len(fetch.messages), "message")
        body = tuple(
            h("div", {"class": f"message {role}"}, h("small", {}, role), block(b)) for role, b in fetch.messages
        )
    else:
        title = many(len(fetch.content), "part")
        body = tuple(_contents(b) for b in fetch.content)
    good = fetch.status == "done"
    use = None
    if good and prompt:
        use = button("btn soft", ["send", fetch.id], icon("use"), "Send to chat")
    elif good:
        use = button("btn soft", ["use_fetch", fetch.id], icon("use"), "Use in chat")
    note = h(
        "span", {"class": "ok" if good else "ok still"}, icon("check") if good else None, seconds(fetch.duration_ms)
    )
    return h(
        "section", {"class": "out"}, h("header", {}, h("h2", {}, title), note, use), h("div", {"class": "result"}, body)
    )


def _contents(item: ContentBlock) -> Node:
    if item.kind == "text" and (item.mime or "").endswith("json"):
        try:
            return value(json.loads(item.text))
        except (ValueError, RecursionError):
            pass
    return block(item)


# Things added to a question -----------------------------------------------------------------------------------


def attach_call(call: ToolCall) -> Attachment:
    data = (
        call.structured if call.structured is not None else "\n".join(b.text for b in call.content if b.kind == "text")
    )
    text = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False, default=str)
    arguments = json.dumps(call.arguments, ensure_ascii=False, default=str)
    return Attachment(call.server, f"{call.tool} result, {summary(call)}", clip(f"Arguments: {arguments}\n{text}"))


def attach_fetch(fetch: Fetch) -> Attachment:
    text = "\n\n".join(b.text or f"({b.kind}, {len(b.data)} bytes)" for b in fetch.content)
    return Attachment(fetch.server, fetch.label, clip(text))


def attached(item: Attachment, view: ServerView | None) -> Node:
    return h(
        "div",
        {"class": "attached"},
        tile(view),
        h("span", {}, clip(item.label, 100)),
        button("", ["detach"], icon("x"), **{"aria-label": "Remove"}),
    )
