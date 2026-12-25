"""Direction 1, "Instrument". Run: cd docs/v2/design/1 && streamlit run app.py"""

import sys
from pathlib import Path

import streamlit as st

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "shared"))

import data  # noqa: E402
import kit  # noqa: E402
from kit import esc, icon, state, view  # noqa: E402

CALL = {"done": "Done", "waiting": "Waiting", "declined": "Declined"}


def sidebar() -> None:
    with st.sidebar:
        rows = "".join(
            f"""<li class="{s['status']}"><span class="dot"></span><b>{esc(s['name'])}</b><span class="via">{esc(s['via'])}</span>
            <span class="n">{f"{s['tools']} tools" if s['status'] == 'ready' else '<button data-act="add:http">Sign in</button>'}</span></li>"""
            for s in state.servers
        )
        view(
            f"""<div class="brand">{icon('mark')}<b>MCP Playground</b></div>
            <h2 class="side">Servers <button class="tiny" data-act="add" aria-label="Add server">{icon('plus')}Add</button></h2>
            <ul class="servers">{rows or '<li class="none">None connected</li>'}</ul>""",
            "servers",
        )
        kit.session_settings("Before a tool runs")


def nav() -> None:
    counts = {"tools": len(kit.live_tools()), "resources": 3 if state.servers else 0, "prompts": 2 if state.servers else 0}
    tabs = "".join(
        f"""<button data-act="go:{p}" {'aria-current="page"' if state.page == p else ''}>{p.capitalize()}
        {f'<span>{counts[p]}</span>' if counts.get(p) else ''}</button>"""
        for p in ("chat", "tools", "resources", "prompts")
    )
    view(f'<nav class="top">{tabs}</nav>', "nav")


def bar(start: float, ms: float, total: float, kind: str) -> str:
    return f'<span class="bar {kind}" style="left:{start / total:.1%};width:{ms / 1000 / total:.1%}"></span>'


def trace(turn: dict) -> str:
    """One row per step on a shared time axis: when it started and how long it took."""
    total, at, rows = max(turn["secs"], 0.1), 0.0, ""
    for cid in turn["calls"]:
        c = state.calls[cid]
        gap = (c["start"] - at) * 1000
        rows += f"""<div class="step model"><span>Model</span><span class="track">{bar(at, gap, total, 'model')}</span>
            <span class="t">{gap / 1000:.2f} s</span><span></span></div>"""
        ms = c["ms"] or (total - c["start"]) * 1000
        rows += f"""<button class="step call {c['status']}" data-act="open:{cid}" aria-pressed="{str(state.open == cid).lower()}">
            <span class="name">{icon(kit.tool(c['tool'])['kind'])}<code>{c['tool']}</code></span>
            <span class="track">{bar(c['start'], ms, total, c['status'])}</span>
            <span class="t">{kit.secs(c['ms']) or 'Waiting'}</span><span class="go">{kit.summary(c) if c['ms'] else ''}{icon('chevron')}</span></button>"""
        at = c["start"] + (c["ms"] or 0) / 1000
    return f'<div class="trace">{rows}</div>'


def chat() -> None:
    if not state.servers:
        return first_run()
    with st.container(key="thread-open" if state.open else "thread"):
        for i, turn in enumerate(state.turns):
            view(f'<p class="ask">{esc(turn["ask"])}</p>{trace(turn) if turn["calls"] else ""}', f"turn-{i}")
            with st.container(key=f"say-{i}"):
                st.markdown(turn["say"])
            for cid in turn["calls"]:
                if state.calls[cid]["caller"] == "model" and kit.tool(state.calls[cid]["tool"])["kind"] != "read":
                    decision(cid)
    with st.bottom, st.container(key="composer-open" if state.open else "composer"):
        if state.attached:
            view(attached(), "attached")
        kit.composer()
    if state.open:
        panel(state.open)


def decision(cid: str) -> None:
    c = state.calls[cid]
    if c["status"] != "waiting":
        with st.container(key="say-after"):
            st.markdown(data.AFTER[c["status"]])
        return
    view(
        f"""<section class="decide"><header>{icon('shield')}<h3>Run <code>{c['tool']}</code> on {esc(c['server'])}?</h3><span>Changes data</span></header>
        {kit.fields(c['args'])}
        <footer><button class="btn primary" data-act="allow:{cid}">Allow once</button><button class="btn" data-act="decline:{cid}">Decline</button>
        <button class="link" data-act="open:{cid}">Full details</button></footer></section>""",
        f"decide-{cid}",
    )


def attached() -> str:
    c = state.calls[state.attached]
    return f"""<div class="attached">{icon('use')}<span><code>{c['tool']}</code> result, {kit.summary(c)}</span>
        <button data-act="detach" aria-label="Remove">{icon('x')}</button></div>"""


def panel(cid: str) -> None:
    c, t = state.calls[cid], kit.tool(state.calls[cid]["tool"])
    body = kit.result(c) if c["result"] else '<p class="quiet">No result yet.</p>'
    use = f'<button class="btn" data-act="use:{cid}">{icon("use")}Use in chat</button>' if c["caller"] == "you" else ""
    with st.container(key="panel"):
        view(
            f"""<aside aria-label="Tool call details"><header><h2><code>{c['tool']}</code></h2>
            <button class="close" data-act="close" aria-label="Close">{icon('x')}</button></header>
            <dl class="facts"><div><dt>Status</dt><dd class="{c['status']}">{CALL[c['status']]}</dd></div><div><dt>Time</dt><dd>{kit.secs(c['ms']) or '-'}</dd></div>
            <div><dt>Server</dt><dd>{esc(c['server'])}</dd></div><div><dt>Kind</dt><dd>{data.KIND[t['kind']]}</dd></div></dl>
            <p class="why">{esc(c['why'])}.</p>
            <h3>Arguments</h3>{kit.fields(c['args'])}
            <h3>Result</h3>{body}
            <div class="tabs" role="tablist"><button role="tab" data-tab="req" aria-selected="true">Request</button>
            <button role="tab" data-tab="res" aria-selected="false">Response</button></div>
            <div data-pane="req">{kit.code(kit.request(c))}</div><div data-pane="res" hidden>{kit.code(kit.response(c)) if c['result'] else '<p class="quiet">Not sent yet.</p>'}</div>{use}</aside>""",
            "panel-view",
        )


def tools() -> None:
    if not state.servers:
        return nothing("tools")
    left, right = st.columns([3, 7], gap="medium")
    with left, st.container(key="list"):
        needle = st.text_input("Filter tools", placeholder="Filter tools", label_visibility="collapsed", key="filter")
        html = ""
        for server in dict.fromkeys(t["server"] for t in kit.live_tools()):
            items = [t for t in kit.live_tools() if t["server"] == server and needle.lower() in t["name"]]
            html += f'<h3>{esc(server)}<span>{len(items)}</span></h3>' + "".join(
                f"""<button data-act="tool:{t['name']}" {'aria-current="true"' if t['name'] == state.tool else ''} title="{esc(t['about'])}">
                <code>{t['name']}</code><span class="k {t['kind']}" title="{data.KIND[t['kind']]}">{icon(t['kind'])}</span></button>"""
                for t in items
            )
        view(f'<div class="list">{html}</div>', "tool-list")
    with right, st.container(key="work"):
        t = kit.tool(state.tool)
        view(
            f"""<div class="head"><h1><code>{t['name']}</code></h1><span class="k {t['kind']}">{icon(t['kind'])}{data.KIND[t['kind']]}</span>
            <p>{esc(t['about'])}</p></div>""",
            "tool-head",
        )
        with st.container(key="form"):
            kit.tool_fields([1, 1, 1])
            with st.container(horizontal=True, key="form-actions"):
                if st.button("Run tool", type="primary"):
                    state.ran = state.tool == "search_books"
                st.button("Edit as JSON")
        if state.ran:
            c = state.calls["m1"]
            view(
                f"""<section class="out"><header><h2>Result</h2><span class="ok">{icon('check')}Done in {kit.secs(c['ms'])}, matches the output schema</span>
                <button class="btn" data-act="open:m1">{icon('panel')}Details</button><button class="btn" data-act="use:m1">{icon('use')}Use in chat</button></header>
                {kit.result(c)}</section>""",
                "out",
            )
    if state.open:
        panel(state.open)


def simple(items: list, action: str) -> None:
    rows = "".join(f'<tr><td><code>{esc(a)}</code></td><td>{esc(b)}</td><td>{esc(c)}</td><td><button class="btn">{action}</button></td></tr>' for a, b, c in items)
    view(f'<div class="plain"><table>{rows}</table></div>', "plain")


def resources() -> None:
    simple(data.RESOURCES, "Read") if state.servers else nothing("resources")


def prompts() -> None:
    simple(data.PROMPTS, "Preview") if state.servers else nothing("prompts")


def nothing(what: str) -> None:
    view(f'<div class="nothing"><p>No {what} yet. They appear when a server is connected.</p><button class="btn strong" data-act="add">Add server</button></div>', "none")


def first_run() -> None:
    view(
        f"""<div class="first"><div><h1>Connect a server to start</h1><p>Then run its tools by hand, or ask a model to use them and watch each step.</p></div><div>
        <button class="row lead" data-act="example">{icon('library')}<span><b>Start the example server</b><small>A small library desk with 6 tools. Included, no key needed.</small></span><em>Start{icon('arrow')}</em></button>
        <button class="row" data-act="add:stdio">{icon('command')}<span><b>Run a command</b><small>For a server on this computer, over stdio.</small></span>{icon('chevron')}</button>
        <button class="row" data-act="add:http">{icon('web')}<span><b>Connect to a URL</b><small>For a remote server, over Streamable HTTP.</small></span>{icon('chevron')}</button></div></div>""",
        "first",
    )
    with st.bottom, st.container(key="composer"):
        kit.composer()


@st.dialog("Add server", width="medium", on_dismiss=kit.close_dialog)
def dialog() -> None:
    def option(key: str, title: str, text: str) -> str:
        on = state.via == key
        return f"""<button role="radio" aria-checked="{str(on).lower()}" data-act="via:{key}">{icon('command' if key == 'stdio' else 'web')}<b>{title}</b><small>{text}</small></button>"""

    kit.add_server(
        f"""<div class="via" role="radiogroup" aria-label="How to connect">{option('stdio', 'Command', 'Runs on this computer')}{option('http', 'URL', 'Streamable HTTP')}</div>""",
        lambda line, env: f"""<div class="review">{icon('shield')}<div><b>This command runs with your permissions. There is no sandbox.</b>
            <code>{esc(line)}</code><small>It receives {esc(env) + ' and ' if env else ''}basic variables such as PATH, nothing else.</small></div></div>""",
    )


kit.start(HERE, "MCP Playground")
kit.pages(chat=chat, tools=tools, resources=resources, prompts=prompts)
sidebar()
nav()
state.run()
if state.adding:
    dialog()
