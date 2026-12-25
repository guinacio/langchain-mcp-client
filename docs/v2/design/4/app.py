"""Direction 4, "Workbench": the look of 2 with the density of 1. Run: cd docs/v2/design/4 && streamlit run app.py"""

import sys
from pathlib import Path

import streamlit as st

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "shared"))

import data  # noqa: E402
import kit  # noqa: E402
from kit import esc, icon, state, view  # noqa: E402

KNOWN = ("library", "docs", "tickets")
CALL = {"done": "Done", "waiting": "Waiting", "declined": "Declined"}


def hue(server: str) -> str:
    """The class that gives a server its color. Tiles and time bars both use it."""
    return f"s-{server}" if server in KNOWN else "s-other"


def tile(server: str, extra: str = "") -> str:
    return f'<span class="tile {hue(server)}">{icon(server if server in KNOWN else "notes")}{extra}</span>'


def sidebar() -> None:
    def row(s: dict) -> str:
        ready = s["status"] == "ready"
        last = f"{s['tools']} tools" if ready else '<button class="chip" data-act="add:http">Sign in</button>'
        dot = f'<i class="dot {s["status"]}" title="{"Connected" if ready else "Not signed in"}"></i>'
        return f'<li>{tile(s["name"], dot)}<b title="{esc(s["name"])}">{esc(s["name"])}</b><code>{esc(s["via"])}</code><span class="n">{last}</span></li>'

    with st.sidebar:
        rows = "".join(row(s) for s in state.servers) or '<li class="none">None connected yet</li>'
        view(
            f"""<div class="brand">{icon('mark')}<b>MCP Playground</b></div>
            <h2 class="side">Servers<button data-act="add" aria-label="Add server">{icon('plus')}Add</button></h2>
            <ul class="servers">{rows}</ul>""",
            "servers",
        )
        kit.session_settings("Before a tool runs")


def nav() -> None:
    on = bool(state.servers)
    counts = {"tools": len(kit.live_tools()), "resources": len(data.RESOURCES) * on, "prompts": len(data.PROMPTS) * on}
    tabs = ""
    for p in ("chat", "tools", "resources", "prompts"):
        here = 'aria-current="page"' if state.page == p else ""
        count = f"<span>{counts[p]}</span>" if counts.get(p) else ""
        tabs += f'<button data-act="go:{p}" {here}>{icon(p)}{p.capitalize()}{count}</button>'
    view(f'<nav class="top"><div>{tabs}</div></nav>', "nav")


# Chat ---------------------------------------------------------------------------------------------------------


def bar(start: float, end: float, total: float, kind: str) -> str:
    return f'<span class="bar {kind}" style="left:{start / total:.1%};width:{(end - start) / total:.1%}"></span>'


def model_step(start: float, end: float, total: float) -> str:
    return f"""<div class="step model"><span class="name">Model</span><span class="track">{bar(start, end, total, 'model')}</span>
        <span class="t">{end - start:.2f} s</span><span></span></div>"""


def trace(turn: dict) -> str:
    """One row per step on one time axis for the turn. Tool bars have the color of their server."""
    total, at, rows, open_end = turn["secs"], 0.0, "", False
    for cid in turn["calls"]:
        c = state.calls[cid]
        rows += model_step(at, c["start"], total)
        at = c["start"] + c["ms"] / 1000 if c["ms"] else total
        open_end = c["ms"] is None
        kind = kit.tool(c["tool"])["kind"]
        mark = f'<span class="k {kind}" title="{data.KIND[kind]}">{icon(kind)}</span>' if kind != "read" else ""
        got = kit.summary(c) if c["ms"] else ""
        rows += f"""<button class="step call {c['status']}" data-act="open:{cid}" aria-pressed="{str(state.open == cid).lower()}">
            <span class="name">{tile(c['server'])}<code title="{esc(c['tool'])}">{esc(c['tool'])}</code>{mark}</span>
            <span class="track">{bar(c['start'], at, total, f"{c['status']} {hue(c['server'])}")}</span>
            <span class="t">{kit.secs(c['ms']) or CALL[c['status']]}</span><span class="go">{got}{icon('chevron')}</span></button>"""
    if not open_end:
        rows += model_step(at, total, total)
    ticks = "".join(f'<span style="left:{s / total:.1%}">{s} s</span>' for s in range(int(total) + 1) if s < total)
    lines = f"--second:{1 / total:.2%}"
    return f'<div class="trace" style="{lines}"><div class="step axis"><span></span><span class="track">{ticks}</span><span></span><span></span></div>{rows}</div>'


def chat() -> None:
    if not state.servers:
        return first_run()
    with st.container(key="thread-open" if state.open else "thread"):
        if not state.turns:
            ready()
        for i, turn in enumerate(state.turns):
            view(f'<div class="ask"><p>{esc(turn["ask"])}</p></div>{trace(turn) if turn["calls"] else ""}', f"turn-{i}")
            with st.container(key=f"say-{i}"):
                st.markdown(turn["say"])
            for cid in turn["calls"]:
                if kit.tool(state.calls[cid]["tool"])["kind"] != "read":
                    decision(cid)
    with st.bottom, st.container(key="composer-open" if state.open else "composer"):
        if state.attached:
            view(attached(), "attached")
        kit.composer()
    if state.open:
        panel(state.open)


def ready() -> None:
    names = [s["name"] for s in state.servers]
    view(
        f"""<div class="connected">{tile(names[-1])}<div><b>{esc(', '.join(names))} connected</b><p>Ask a question below, or run a tool yourself.</p></div>
        <button class="btn soft" data-act="go:tools">{icon('tools')}See {len(kit.live_tools())} tools</button></div>""",
        "ready",
    )


def decision(cid: str) -> None:
    c = state.calls[cid]
    t = kit.tool(c["tool"])
    if c["status"] != "waiting":
        with st.container(key="say-after"):
            st.markdown(data.AFTER[c["status"]])
        return
    view(
        f"""<section class="decide"><header>{tile(c['server'])}<div><h3>{esc(t['title'])}?</h3>
        <p><code>{esc(c['tool'])}</code> on {esc(c['server'])}. {esc(t['about'])}</p></div><span class="chip">{icon('write')}{data.KIND[t['kind']]}</span></header>
        {kit.fields(c['args'])}
        <footer><button class="btn primary" data-act="allow:{cid}">Allow once</button><button class="btn" data-act="decline:{cid}">Decline</button>
        <button class="link" data-act="open:{cid}">Full details</button></footer></section>""",
        f"decide-{cid}",
    )


def attached() -> str:
    c = state.calls[state.attached]
    return f"""<div class="attached">{tile(c['server'])}<span><code>{esc(c['tool'])}</code> result, {kit.summary(c)}</span>
        <button data-act="detach" aria-label="Remove">{icon('x')}</button></div>"""


def panel(cid: str) -> None:
    c = state.calls[cid]
    t = kit.tool(c["tool"])
    body = kit.result(c) if c["result"] else '<p class="quiet">Nothing yet. The tool has not run.</p>'
    got = kit.code(kit.response(c)) if c["result"] else '<p class="quiet">Nothing yet.</p>'
    use = f'<button class="btn primary" data-act="use:{cid}">{icon("use")}Use in chat</button>' if c["caller"] == "you" else ""
    facts = {"Status": CALL[c["status"]], "Time": kit.secs(c["ms"]) or "-", "Server": c["server"], "Kind": data.KIND[t["kind"]]}
    grid = "".join(f'<div class="{c["status"] if k == "Status" else ""}"><dt>{k}</dt><dd>{esc(v)}</dd></div>' for k, v in facts.items())
    with st.container(key="panel"):
        view(
            f"""<aside aria-label="Tool call details"><header>{tile(c['server'])}<div><h2><code>{esc(c['tool'])}</code></h2><p>{esc(c['why'])}</p></div>
            <button class="close" data-act="close" aria-label="Close">{icon('x')}</button></header>
            <dl class="facts">{grid}</dl>
            <h3>Arguments</h3>{kit.fields(c['args'])}
            <h3>Result</h3>{body}
            <div class="seg" role="tablist"><button role="tab" data-tab="req" aria-selected="true">Request</button><button role="tab" data-tab="res" aria-selected="false">Response</button></div>
            <div data-pane="req">{kit.code(kit.request(c))}</div><div data-pane="res" hidden>{got}</div>{use}</aside>""",
            "panel-view",
        )


# Tools --------------------------------------------------------------------------------------------------------


def tool_row(t: dict) -> str:
    here = 'aria-current="true"' if t["name"] == state.tool else ""
    kind = f'<span class="k {t["kind"]}">{icon(t["kind"])}{data.KIND[t["kind"]]}</span>' if t["kind"] != "read" else ""
    return f'<button data-act="tool:{t["name"]}" {here} title="{esc(t["about"])}"><code>{esc(t["name"])}</code>{kind}</button>'


def tools() -> None:
    if not state.servers:
        return nothing("tools")
    left, right = st.columns([3, 7], gap="small")
    with left, st.container(key="list"):
        needle = st.text_input("Filter tools", placeholder="Filter tools", label_visibility="collapsed", key="filter").lower()
        html = ""
        for server in dict.fromkeys(t["server"] for t in kit.live_tools()):
            items = [t for t in kit.live_tools() if t["server"] == server and needle in f"{t['title']} {t['name']}".lower()]
            rows = "".join(tool_row(t) for t in items) or '<p class="quiet">No match</p>'
            html += f"<section><h3>{tile(server)}{esc(server)}<span>{len(items)}</span></h3>{rows}</section>"
        view(f'<div class="list">{html}</div>', "tool-list")
    with right, st.container(key="work"):
        t = kit.tool(state.tool)
        with st.container(key="form"):
            view(
                f"""<div class="head">{tile(t['server'])}<div><h1><code>{esc(t['name'])}</code></h1><p>{esc(t['about'])}</p></div>
                <span class="k {t['kind']}">{icon(t['kind'])}{data.KIND[t['kind']]}</span></div>""",
                "tool-head",
            )
            kit.tool_fields([1, 1, 1])
            with st.container(horizontal=True, key="form-actions"):
                if st.button("Run tool", type="primary"):
                    state.ran = state.tool == "search_books"
                st.button("Edit as JSON", type="tertiary")
        if state.ran:
            c = state.calls["m1"]
            view(
                f"""<section class="out"><header><h2>{kit.summary(c)}</h2><span class="ok">{icon('check')}{kit.secs(c['ms'])}, matches the output schema</span>
                <button class="btn" data-act="open:m1">{icon('panel')}Details</button><button class="btn soft" data-act="use:m1">{icon('use')}Use in chat</button></header>
                {kit.result(c)}</section>""",
                "out",
            )
    if state.open:
        panel(state.open)


# Other pages --------------------------------------------------------------------------------------------------


def simple(items: list, action: str) -> None:
    rows = "".join(
        f'<tr><td><code>{esc(a)}</code></td><td>{esc(b)}</td><td class="quiet">{esc(c)}</td><td><button class="btn">{action}</button></td></tr>'
        for a, b, c in items
    )
    view(f'<div class="plain"><table>{rows}</table></div>', "plain")


def resources() -> None:
    simple(data.RESOURCES, "Read") if state.servers else nothing("resources")


def prompts() -> None:
    simple(data.PROMPTS, "Preview") if state.servers else nothing("prompts")


def nothing(what: str) -> None:
    view(
        f"""<div class="nothing">{icon('box')}<h2>No {what} yet</h2><p>They appear when a server is connected.</p>
        <button class="btn primary" data-act="add">Add server</button></div>""",
        "none",
    )


def first_run() -> None:
    def way(via: str, picture: str, title: str, text: str) -> str:
        return f'<button data-act="add:{via}">{icon(picture)}<span><b>{title}</b><small>{text}</small></span>{icon("chevron")}</button>'

    names = "".join(f"<code>{t[0]}</code>" for t in data.TOOLS if t[4] == "library")
    view(
        f"""<div class="first"><h1>What would you like to connect?</h1><p>Run a server's tools yourself, or let a model use them while you watch each step.</p>
        <div class="lead">{tile('library')}<div><b>Library desk, the example server</b><small>6 tools over stdio. Included, no key needed.</small></div>
        <button class="btn primary" data-act="example">Start example</button><div class="names">{names}</div></div>
        <div class="pair">{way('stdio', 'command', 'Run a command', 'A server on this computer, over stdio')}{way('http', 'web', 'Connect to a URL', 'A remote server, over Streamable HTTP')}</div></div>""",
        "first",
    )
    with st.bottom, st.container(key="composer"):
        kit.composer()


@st.dialog("Add server", width="medium", on_dismiss=kit.close_dialog)
def dialog() -> None:
    def option(key: str, picture: str, title: str, text: str) -> str:
        on = str(state.via == key).lower()
        return f'<button role="radio" aria-checked="{on}" data-act="via:{key}">{icon(picture)}<span><b>{title}</b><small>{text}</small></span></button>'

    def review(line: str, env: str) -> str:
        gets = f"<code>{esc(env)}</code> and basics" if env else "basics"
        return f"""<div class="review"><b>{icon('shield')}Check this command before you allow it</b><code class="line">{esc(line)}</code>
            <p>It runs with your permissions and without a sandbox. It receives {gets} like <code>PATH</code>.</p></div>"""

    kit.add_server(
        f"""<div class="via" role="radiogroup" aria-label="How to connect">{option('stdio', 'command', 'Run a command', 'On this computer, over stdio')}
        {option('http', 'web', 'Connect to a URL', 'Streamable HTTP')}</div>""",
        review,
    )


kit.start(HERE, "MCP Playground")
kit.pages(chat=chat, tools=tools, resources=resources, prompts=prompts)
sidebar()
nav()
state.run()
if state.adding:
    dialog()
