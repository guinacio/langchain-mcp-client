"""Direction 3, "Folio". Run: cd docs/v2/design/3 && streamlit run app.py"""

import sys
from pathlib import Path

import streamlit as st

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "shared"))

import data  # noqa: E402
import kit  # noqa: E402
from kit import esc, icon, state, view  # noqa: E402



def sidebar() -> None:
    with st.sidebar:
        links = "".join(
            f"""<button data-act="go:{p}" {'aria-current="page"' if state.page == p else ''}>{icon(p)}{p.capitalize()}</button>"""
            for p in ("chat", "tools", "resources", "prompts")
        )
        rows = "".join(
            f"""<li><b>{esc(s['name'])}</b>{f"<small>{s['tools']} tools over {s['via']}</small>" if s['status'] == 'ready' else '<button data-act="add:http">Sign in to use it</button>'}</li>"""
            for s in state.servers
        )
        view(
            f"""<div class="brand">MCP<br>Playground</div><nav>{links}</nav>
            <h2 class="side">Servers<button data-act="add" aria-label="Add server">{icon('plus')}</button></h2>
            <ul class="servers">{rows or '<li class="none">None connected yet</li>'}</ul>""",
            "servers",
        )
        kit.session_settings("Before a tool runs")


def nav() -> None:
    """The pages are listed in the sidebar in this direction."""


def chat() -> None:
    if not state.servers:
        return first_run()
    with st.container(key="thread-open" if state.open else "thread"):
        for i, turn in enumerate(state.turns):
            view(f'<h1 class="ask">{esc(turn["ask"])}</h1>', f"ask-{i}")
            done = [c for c in turn["calls"] if state.calls[c]["status"] != "waiting"]
            if done:
                view("".join(call(c) for c in done), f"calls-{i}")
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
    """The result itself is on the page. The side panel adds how it was made."""
    c = state.calls[cid]
    newest = cid in state.turns[-1]["calls"]
    body = kit.result(c) if c["result"] and newest else ""
    return f"""<section class="call {'on' if state.open == cid else ''}"><button data-act="open:{cid}"><code>{c['tool']}</code>
        <span>{esc(c['server'])}, {kit.summary(c)}{f", {kit.secs(c['ms'])}" if c['ms'] else ''}</span><em>Details{icon('chevron')}</em></button>{body}</section>"""


def decision(cid: str) -> None:
    c = state.calls[cid]
    t = kit.tool(c["tool"])
    view(
        f"""<section class="decide"><div><h2>{esc(t['title'])}?</h2><p>{esc(t['about'])} The server says that it changes data.</p>
        <footer><button class="btn primary" data-act="allow:{cid}">Allow once</button><button class="btn" data-act="decline:{cid}">Decline</button></footer></div>
        <div>{kit.fields({'tool': c['tool'], 'server': c['server'], **c['args']})}<button class="link" data-act="open:{cid}">Full details</button></div></section>""",
        f"decide-{cid}",
    )


def attached() -> str:
    c = state.calls[state.attached]
    return f"""<div class="attached">{icon('use')}<span>The model will see <code>{c['tool']}</code>, {kit.summary(c)}</span>
        <button data-act="detach" aria-label="Remove">{icon('x')}</button></div>"""


def panel(cid: str) -> None:
    c = state.calls[cid]
    t = kit.tool(c["tool"])
    status = {"done": "Finished", "waiting": "Waiting for you", "declined": "Declined"}[c["status"]]
    facts = {"Status": status, "Server": c["server"], "Kind": data.KIND[t["kind"]]} | ({"Time": kit.secs(c["ms"])} if c["ms"] else {})
    got = f"<h3>Response</h3>{kit.code(kit.response(c))}" if c["result"] else ""
    use = f'<button class="btn solid" data-act="use:{cid}">Use in chat</button>' if c["caller"] == "you" else ""
    with st.container(key="panel"):
        view(
            f"""<aside aria-label="Tool call details"><button class="close" data-act="close" aria-label="Close">{icon('x')}</button>
            <h2>{esc(t['title'])}</h2><p class="why">{esc(c['why'])}.</p>{use}
            <div class="facts">{kit.fields(facts)}</div>
            <h3>Request</h3>{kit.code(kit.request(c))}{got}</aside>""",
            "panel-view",
        )


def tools() -> None:
    if not state.servers:
        return nothing("tools")
    left, right = st.columns([3, 8], gap="large")
    with left, st.container(key="list"):
        needle = st.text_input("Find a tool", placeholder="Find a tool", label_visibility="collapsed", key="filter")
        html = ""
        for server in dict.fromkeys(t["server"] for t in kit.live_tools()):
            items = [t for t in kit.live_tools() if t["server"] == server and needle.lower() in f"{t['title']} {t['name']}".lower()]
            html += f"<h3>{esc(server)}</h3>" + "".join(
                f"""<button data-act="tool:{t['name']}" {'aria-current="true"' if t['name'] == state.tool else ''}>{esc(t['title'])}
                {f'<span class="k {t["kind"]}" title="{data.KIND[t["kind"]]}">{icon(t["kind"])}</span>' if t['kind'] != 'read' else ''}</button>"""
                for t in items
            )
        view(f'<div class="list">{html}</div>', "tool-list")
    with right:
        t = kit.tool(state.tool)
        view(f'<div class="head"><h1>{esc(t["title"])}</h1><p>{esc(t["about"])} <span>{data.KIND[t["kind"]]}, from {esc(t["server"])}.</span></p></div>', "tool-head")
        with st.container(key="form"):
            kit.tool_fields([1, 1, 1])
            with st.container(horizontal=True, key="form-actions"):
                if st.button("Run tool", type="primary"):
                    state.ran = state.tool == "search_books"
                st.button("Edit as JSON", type="tertiary")
        if state.ran:
            c = state.calls["m1"]
            view(
                f"""<section class="out"><header><h2>3 items</h2><p>{kit.secs(c['ms'])}, matches the output schema</p>
                <button class="link" data-act="open:m1">Details</button><button class="btn line" data-act="use:m1">Use in chat</button></header>{kit.result(c)}</section>""",
                "out",
            )
    if state.open:
        panel(state.open)


def simple(title: str, items: list, action: str) -> None:
    rows = "".join(f'<li><div><h2>{esc(b)}</h2><p><code>{esc(a)}</code>{esc(c)}</p></div><button class="btn line">{action}</button></li>' for a, b, c in items)
    view(f'<div class="head"><h1>{title}</h1></div><ul class="plain">{rows}</ul>', "plain")


def resources() -> None:
    simple("Resources", data.RESOURCES, "Read") if state.servers else nothing("resources")


def prompts() -> None:
    simple("Prompts", data.PROMPTS, "Preview") if state.servers else nothing("prompts")


def nothing(what: str) -> None:
    view(f'<div class="nothing head"><h1>No {what} yet</h1><p>They appear when a server is connected.</p><button class="btn solid" data-act="add">Add server</button></div>', "none")


def first_run() -> None:
    view(
        f"""<div class="first"><h1>Connect a server,<br>then ask it something.</h1>
        <div class="lead"><div><h2>Start with the example</h2><p>A library desk with 6 tools. It is included and needs no key.</p></div><button class="btn primary" data-act="example">Start example</button></div>
        <div class="pair"><button data-act="add:stdio"><h2>Run a command</h2><p>For a server on this computer, over stdio.</p><em>Set up{icon('arrow')}</em></button>
        <button data-act="add:http"><h2>Connect to a URL</h2><p>For a remote server, over Streamable HTTP.</p><em>Set up{icon('arrow')}</em></button></div></div>""",
        "first",
    )
    with st.bottom, st.container(key="composer"):
        kit.composer()


@st.dialog("Add server", width="medium", on_dismiss=kit.close_dialog)
def dialog() -> None:
    def option(key: str, title: str) -> str:
        return f'<button role="radio" aria-checked="{str(state.via == key).lower()}" data-act="via:{key}">{title}</button>'

    kit.add_server(
        f"""<div class="via" role="radiogroup" aria-label="How to connect">{option('stdio', 'Command on this computer')}{option('http', 'URL')}</div>""",
        lambda line, env: f"""<div class="review"><h2>This will run on your computer</h2><code>{esc(line)}</code>
            <p>It has your permissions and no sandbox. It receives {esc(env) + ' and ' if env else ''}basics like PATH.</p></div>""",
    )


kit.start(HERE, "MCP Playground")
kit.pages(chat=chat, tools=tools, resources=resources, prompts=prompts)
sidebar()
nav()
state.run()
if state.adding:
    dialog()
