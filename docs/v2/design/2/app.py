"""Direction 2, "Studio". Run: cd docs/v2/design/2 && streamlit run app.py"""

import sys
from pathlib import Path

import streamlit as st

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "shared"))

import data  # noqa: E402
import kit  # noqa: E402
from kit import esc, icon, state, view  # noqa: E402

SERVER_ICON = {"library": "library", "docs": "docs", "tickets": "tickets"}


def tile(server: str) -> str:
    """Every server has its own color and icon. They follow the server into the chat and the tool list."""
    known = server if server in SERVER_ICON else "other"
    return f'<span class="tile {known}">{icon(SERVER_ICON.get(server, "notes"))}</span>'


def sidebar() -> None:
    with st.sidebar:
        cards = "".join(
            f"""<li>{tile(s['name'])}<span><b>{esc(s['name'])}</b><small>{f"{s['tools']} tools" if s['status'] == 'ready' else 'Not signed in'}</small></span>
            {'<span class="live" title="Connected"></span>' if s['status'] == 'ready' else '<button class="chip" data-act="add:http">Sign in</button>'}</li>"""
            for s in state.servers
        )
        empty = f'<li class="none">{icon("box")}<span>Your servers will be listed here.</span></li>'
        view(
            f"""<div class="brand">{icon('mark')}<b>MCP Playground</b></div>
            <h2 class="side">Servers</h2><ul class="servers">{cards or empty}
            <li class="new"><button data-act="add">{icon('plus')}Add server</button></li></ul>""",
            "servers",
        )
        kit.session_settings("Before a tool runs")


def nav() -> None:
    tabs = "".join(
        f"""<button data-act="go:{p}" {'aria-current="page"' if state.page == p else ''}>{icon(p)}{p.capitalize()}</button>"""
        for p in ("chat", "tools", "resources", "prompts")
    )
    view(f'<nav class="top {'beside' if state.open else ''}"><div>{tabs}</div></nav>', "nav")


def chat() -> None:
    if not state.servers:
        return first_run()
    with st.container(key="thread-open" if state.open else "thread"):
        for i, turn in enumerate(state.turns):
            view(f'<div class="ask"><p>{esc(turn["ask"])}</p></div>', f"ask-{i}")
            quiet = [c for c in turn["calls"] if state.calls[c]["status"] != "waiting"]
            if quiet:
                view("".join(call(c) for c in quiet), f"calls-{i}")
            with st.container(key=f"say-{i}"):
                st.markdown(turn["say"])
            for cid in turn["calls"]:
                if kit.tool(state.calls[cid]["tool"])["kind"] != "read" and not after(cid):
                    decision(cid)
    with st.bottom, st.container(key="composer-open" if state.open else "composer"):
        if state.attached:
            view(attached(), "attached")
        kit.composer()
    if state.open:
        panel(state.open)


def after(cid: str) -> bool:
    """What the model says once the person has answered. True when there is no question left."""
    status = state.calls[cid]["status"]
    if status == "waiting":
        return False
    with st.container(key="say-after"):
        st.markdown(data.AFTER[status])
    return True


def call(cid: str) -> str:
    c = state.calls[cid]
    t = kit.tool(c["tool"])
    return f"""<button class="call" data-act="open:{cid}" aria-pressed="{str(state.open == cid).lower()}">{tile(c['server'])}
        <span class="what"><b>{esc(t['title'])}</b><small>{esc(', '.join(f'{k} {v}' for k, v in c['args'].items()))}</small></span>
        <span class="got">{kit.summary(c)}</span><span class="time">{kit.secs(c['ms'])}</span>{icon('chevron')}</button>"""


def decision(cid: str) -> None:
    c = state.calls[cid]
    t = kit.tool(c["tool"])
    view(
        f"""<section class="decide"><header>{tile(c['server'])}<div><h3>{esc(t['title'])}?</h3><p>{esc(t['about'])}</p></div><span class="chip gold">{icon('write')}Changes data</span></header>
        {kit.fields(c['args'])}
        <footer><button class="btn primary" data-act="allow:{cid}">Allow once</button><button class="btn" data-act="decline:{cid}">Decline</button>
        <button class="link" data-act="open:{cid}">Full details</button></footer></section>""",
        f"decide-{cid}",
    )


def attached() -> str:
    c = state.calls[state.attached]
    return f"""<div class="attached">{tile(c['server'])}<span><b>{esc(kit.tool(c['tool'])['title'])}</b> result, {kit.summary(c)}</span>
        <button data-act="detach" aria-label="Remove">{icon('x')}</button></div>"""


def panel(cid: str) -> None:
    c = state.calls[cid]
    t = kit.tool(c["tool"])
    body = kit.result(c) if c["result"] else '<p class="quiet">Nothing yet. The tool has not run.</p>'
    sent = kit.code(kit.response(c)) if c["result"] else '<p class="quiet">Nothing yet.</p>'
    use = f'<button class="btn primary" data-act="use:{cid}">{icon("use")}Use in chat</button>' if c["caller"] == "you" else ""
    with st.container(key="panel"):
        view(
            f"""<aside aria-label="Tool call details"><header>{tile(c['server'])}<div><h2>{esc(t['title'])}</h2><code>{c['tool']}</code></div>
            <button class="close" data-act="close" aria-label="Close">{icon('x')}</button></header>
            <p class="why">{icon('read' if t['kind'] == 'read' else 'shield')}{esc(c['why'])}{f", in {kit.secs(c['ms'])}" if c['ms'] else ''}.</p>
            <div class="seg" role="tablist"><button role="tab" data-tab="sum" aria-selected="true">Summary</button><button role="tab" data-tab="req" aria-selected="false">Request</button>
            <button role="tab" data-tab="res" aria-selected="false">Response</button></div>
            <div data-pane="sum"><h3>Sent</h3>{kit.fields(c['args'])}<h3>Received</h3>{body}</div>
            <div data-pane="req" hidden>{kit.code(kit.request(c))}</div><div data-pane="res" hidden>{sent}</div>{use}</aside>""",
            "panel-view",
        )


def tools() -> None:
    if not state.servers:
        return nothing("tools")
    left, right = st.columns([4, 8], gap="medium")
    with left, st.container(key="list"):
        needle = st.text_input("Find a tool", placeholder="Find a tool", label_visibility="collapsed", key="filter")
        html = ""
        for server in dict.fromkeys(t["server"] for t in kit.live_tools()):
            items = [t for t in kit.live_tools() if t["server"] == server and needle.lower() in f"{t['title']} {t['name']}".lower()]
            html += f"<section><h3>{tile(server)}{esc(server)}</h3>" + "".join(
                f"""<button data-act="tool:{t['name']}" {'aria-current="true"' if t['name'] == state.tool else ''}><b>{esc(t['title'])}</b>
                {f'<small class="{t["kind"]}">{icon(t["kind"])}{data.KIND[t["kind"]]}</small>' if t['kind'] != 'read' else ''}</button>"""
                for t in items
            ) + ("" if items else '<p class="quiet">No match</p>') + "</section>"
        view(f'<div class="list">{html}</div>', "tool-list")
    with right:
        t = kit.tool(state.tool)
        with st.container(key="form"):
            view(f'<div class="head">{tile(t["server"])}<div><h1>{esc(t["title"])}</h1><p>{esc(t["about"])}</p></div></div>', "tool-head")
            kit.tool_fields([1, 1, 1])
            with st.container(horizontal=True, key="form-actions"):
                if st.button("Run tool", type="primary"):
                    state.ran = state.tool == "search_books"
                st.button("Edit as JSON", type="tertiary")
        if state.ran:
            c = state.calls["m1"]
            view(
                f"""<section class="out"><header><div><h2>3 items</h2><p>{icon('check')}Ran in {kit.secs(c['ms'])} and matches the output schema</p></div>
                <button class="btn" data-act="open:m1">Details</button><button class="btn soft" data-act="use:m1">{icon('use')}Use in chat</button></header>
                {kit.result(c)}</section>""",
                "out",
            )
    if state.open:
        panel(state.open)


def simple(items: list, action: str, name: str) -> None:
    cards = "".join(f'<li>{icon(name)}<span><b>{esc(b)}</b><small>{esc(a)}</small></span><em>{esc(c)}</em><button class="btn">{action}</button></li>' for a, b, c in items)
    view(f'<ul class="plain">{cards}</ul>', "plain")


def resources() -> None:
    simple(data.RESOURCES, "Read", "resources") if state.servers else nothing("resources")


def prompts() -> None:
    simple(data.PROMPTS, "Preview", "prompts") if state.servers else nothing("prompts")


def nothing(what: str) -> None:
    view(f'<div class="nothing">{icon("box")}<h2>No {what} yet</h2><p>They appear when a server is connected.</p><button class="btn primary" data-act="add">Add server</button></div>', "none")


def first_run() -> None:
    view(
        f"""<div class="first"><h1>What would you like to connect?</h1><p>Run a server's tools yourself, or let a model use them while you watch.</p>
        <button class="lead" data-act="example">{tile('library')}<span><b>Library desk, the example server</b><small>Search books, renew loans and see how approval works. Included, no key needed.</small></span><em>Start</em></button>
        <div class="pair"><button data-act="add:stdio">{icon('command')}<b>Run a command</b><small>A server on this computer, over stdio</small></button>
        <button data-act="add:http">{icon('web')}<b>Connect to a URL</b><small>A remote server, over Streamable HTTP</small></button></div></div>""",
        "first",
    )
    with st.bottom, st.container(key="composer"):
        kit.composer()


@st.dialog("Add server", width="medium", on_dismiss=kit.close_dialog)
def dialog() -> None:
    def option(key: str, title: str, text: str) -> str:
        on = str(state.via == key).lower()
        return f"""<button role="radio" aria-checked="{on}" data-act="via:{key}">{icon('command' if key == 'stdio' else 'web')}<span><b>{title}</b><small>{text}</small></span></button>"""

    kit.add_server(
        f"""<div class="via" role="radiogroup" aria-label="How to connect">{option('stdio', 'Run a command', 'On this computer')}{option('http', 'Connect to a URL', 'Streamable HTTP')}</div>""",
        lambda line, env: f"""<div class="review"><b>{icon('shield')}Check this command before you allow it</b>
            <code>{esc(line)}</code><p>It runs with your permissions and without a sandbox. It receives {esc(env) + ' and ' if env else ''}basics like PATH.</p></div>""",
    )


kit.start(HERE, "MCP Playground")
kit.pages(chat=chat, tools=tools, resources=resources, prompts=prompts)
sidebar()
nav()
state.run()
if state.adding:
    dialog()
