"""State, actions and small HTML helpers that all three directions use. No visual decisions live here.

`view` is one Streamlit component (st.components.v2). It draws HTML in the page and reports clicks on
elements with a `data-act` attribute. All data goes through `esc` before it reaches the HTML.
"""

import json
import re
from html import escape
from pathlib import Path

import streamlit as st

import data

state = st.session_state

_JS = """
export default function ({ data, parentElement, setTriggerValue }) {
  let root = parentElement.querySelector(":scope > .mcp");
  if (!root) {
    root = document.createElement("div");
    root.className = "mcp";
    parentElement.appendChild(root);
  }
  if (root._html !== data) {
    root.innerHTML = data;
    root._html = data;
    // A question for the person must be on screen without scrolling.
    const ask = root.querySelector(".decide");
    if (ask) document.fonts.ready.then(() => setTimeout(() => ask.scrollIntoView({ block: "nearest" }), 200));
  }
  // Dialogs are drawn outside the element where Streamlit sets color-scheme, and light-dark() needs it.
  if (getComputedStyle(root).colorScheme === "normal") {
    const [r, g, b] = getComputedStyle(root).getPropertyValue("--st-background-color").match(/\\w\\w/g).map((x) => parseInt(x, 16));
    root.style.colorScheme = r + g + b < 384 ? "dark" : "light";
  }
  root.onclick = (event) => {
    const tab = event.target.closest("[data-tab]");
    if (tab) {
      root.querySelectorAll("[data-tab]").forEach((t) => t.setAttribute("aria-selected", t === tab));
      root.querySelectorAll("[data-pane]").forEach((p) => (p.hidden = p.dataset.pane !== tab.dataset.tab));
      return;
    }
    const target = event.target.closest("[data-act]");
    if (target) setTriggerValue("act", target.dataset.act);
  };
}
"""


def esc(value: object) -> str:
    return escape(str(value))


def start(root: Path, title: str) -> None:
    """Page setup, stylesheet, icons and state."""
    st.set_page_config(title, str(root / "icons" / "mark.svg"), layout="wide", initial_sidebar_state="locked")
    st.html(root / "style.css")
    global _view, _icons
    _view = st.components.v2.component("mcp_view", js=_JS, isolate_styles=False)
    _icons = {p.stem: p.read_text() for p in (root / "icons").glob("*.svg")}
    empty = st.query_params.get("state") == "empty"
    for key, value in {
        "servers": [] if empty else list(data.SERVERS), "calls": data.calls(), "turns": [] if empty else [dict(t) for t in data.TURNS],
        "open": None, "tool": "search_books", "adding": False, "via": "stdio", "ran": True, "attached": None, "goto": None,
    }.items():
        state.setdefault(key, value)


def icon(name: str) -> str:
    return f'<span class="i" aria-hidden="true">{_icons[name]}</span>'


def view(html: str, key: str) -> None:
    _view(data=re.sub(r"\n\s*", "", html), key=f"v-{key}", on_act_change=lambda: act(state[f"v-{key}"].act))


def act(command: str | None) -> None:
    """Every click ends here. The command is `verb` or `verb:argument`."""
    verb, _, arg = (command or "").partition(":")
    if verb == "go":
        state.goto = arg
    elif verb == "open":
        state.open = None if state.open == arg else arg
    elif verb == "close":
        state.open = None
    elif verb == "allow":
        state.calls[arg] |= {"status": "done", "ms": 650, "result": data.RENEWED, "why": "You allowed this call"}
    elif verb == "decline":
        state.calls[arg] |= {"status": "declined", "why": "You declined this call"}
    elif verb == "tool":
        state.tool, state.ran = arg, arg == "search_books"
    elif verb == "use":
        state.attached, state.goto, state.open = arg, "chat", None
    elif verb == "detach":
        state.attached = None
    elif verb == "add":
        state.adding, state.via = True, arg or "stdio"
    elif verb == "via":
        state.via = arg
    elif verb == "example":
        state.servers = [data.SERVERS[0]]


def pages(**functions) -> None:
    """One page per job, each with its own address. The navigation itself is drawn by the direction."""
    found = {name: st.Page(fn, title=name.capitalize(), url_path=name, default=name == "chat") for name, fn in functions.items()}
    page = st.navigation(list(found.values()), position="hidden")
    if state.goto:
        target, state.goto = state.goto, None
        st.switch_page(found[target])
    state.page = page.title.lower()
    state.run = page.run


def send() -> None:
    state.turns.append(
        {"ask": state.message, "calls": [], "secs": 0, "say": "This is a design with fake data. No model is connected."}
    )
    state.attached = None


def session_settings(approval: str) -> None:
    """Pinned to the bottom of the sidebar by each stylesheet, through its own key."""
    with st.container(key="session"):
        st.selectbox("Model", data.MODELS, key="model")
        st.selectbox(approval, data.POLICIES, key="policy")


def composer(placeholder: str = "Ask something that needs a tool") -> None:
    off = not state.servers
    st.chat_input("Connect a server first" if off else placeholder, key="message", on_submit=send, disabled=off)


# Data to HTML -------------------------------------------------------------------------------------------------


def tool(name: str) -> dict:
    return dict(zip(("name", "title", "about", "kind", "server"), next(t for t in data.TOOLS if t[0] == name)))


def live_tools() -> list[dict]:
    ready = {s["name"] for s in state.servers if s["status"] == "ready"}
    return [tool(t[0]) for t in data.TOOLS if t[4] in ready]


def rows_of(call: dict) -> list[dict] | None:
    return next((v for v in (call["result"] or {}).values() if isinstance(v, list)), None)


def summary(call: dict) -> str:
    """Only what can be read from the result itself."""
    if call["status"] == "waiting":
        return "Waiting for you"
    if call["status"] == "declined":
        return "Declined"
    rows = rows_of(call)
    return f"{len(rows)} items" if rows else f"{len(call['result'])} fields"


def secs(ms: int | None) -> str:
    return "" if ms is None else f"{ms / 1000:.2f} s"


def cell(value: object) -> str:
    if isinstance(value, bool):
        return f'<span class="bool {str(value).lower()}">{"Yes" if value else "No"}</span>'
    return esc(value)


def table(rows: list[dict]) -> str:
    """A small result. Long results would use st.dataframe instead."""
    kinds = {k: "num" if isinstance(v, int) and not isinstance(v, bool) else "txt" for k, v in rows[0].items()}
    head = "".join(f'<th class="{kinds[k]}">{esc(k)}</th>' for k in rows[0])
    body = "".join("<tr>" + "".join(f'<td class="{kinds[k]}{' long' if ' ' in str(v) else ''}">{cell(v)}</td>' for k, v in r.items()) + "</tr>" for r in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def fields(values: dict) -> str:
    return '<dl class="fields">' + "".join(f"<div><dt>{esc(k)}</dt><dd>{cell(v)}</dd></div>" for k, v in values.items()) + "</dl>"


def result(call: dict) -> str:
    rows = rows_of(call)
    return table(rows) if rows else fields(call["result"])


def code(value: object) -> str:
    text = esc(json.dumps(value, indent=2, ensure_ascii=False)).replace("&quot;", '"')
    text = re.sub(r'("[^"\n]*")(: )', r'<b>\1</b>\2', text)
    text = text.replace("\n", "&#10;")  # `view` removes line breaks between tags
    return f'<pre class="code" tabindex="0">{text}</pre>'


def request(call: dict) -> dict:
    return {"method": "tools/call", "params": {"name": call["tool"], "arguments": call["args"]}}


def response(call: dict) -> dict:
    return {"structuredContent": call["result"], "isError": False}


# Shared behavior with native widgets -------------------------------------------------------------------------


def tool_fields(columns: list[int]) -> None:
    """The form for search_books. Every other tool shows one text field in this design."""
    if state.tool != "search_books":
        st.text_input("query", placeholder="Required", key=f"arg-{state.tool}")
        return
    st.text_input("query", "cities", help="Words to look for. Required.", key="arg-query")
    subject, limit, shelf = st.columns(columns)
    subject.selectbox("subject", data.SUBJECTS, index=0, placeholder="Not sent", key="arg-subject")
    limit.number_input("limit", 1, 50, 5, key="arg-limit")
    shelf.selectbox("on_shelf", ["Yes", "No"], index=None, placeholder="Not sent", key="arg-shelf")


def close_dialog() -> None:
    state.adding = False


def add_server(choices: str, review) -> None:
    """Body of the add server dialog. `choices` and `review` are drawn by the direction."""
    view(choices, "via")
    new = data.NEW_COMMAND
    if state.via == "stdio":
        name, command = st.columns([1, 1])
        name.text_input("Name", new["name"], key="new-name")
        command.text_input("Command", new["command"], key="new-command")
        st.text_input("Arguments", new["args"], key="new-args")
        st.text_input("Environment variables to pass", new["env"], help="Names only. Nothing else is passed.", key="new-env")
        view(review(f"{state['new-command']} {state['new-args']}", state["new-env"]), "review")
        label = "Allow and start"
    else:
        name, auth = st.columns([1, 1])
        name.text_input("Name", "notes", key="http-name")
        auth.selectbox("Sign in with", ["OAuth", "Bearer token", "Custom header", "Nothing"], key="http-auth")
        st.text_input("Address", placeholder="https://example.com/mcp", key="http-url")
        label = "Connect"
    with st.container(horizontal=True, horizontal_alignment="right", key="dialog-actions"):
        cancel = st.button("Cancel", key="dialog-cancel")
        ok = st.button(label, type="primary", key="dialog-ok")
    if cancel or ok:
        state.adding = False
        if ok:
            made = {"name": state.get("new-name") or state.get("http-name"), "via": state.via, "target": "", "status": "ready", "tools": 0}
            state.servers = [*state.servers, made]
        st.rerun()
