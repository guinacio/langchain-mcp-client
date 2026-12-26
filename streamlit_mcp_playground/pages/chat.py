"""Ask a model, and see each step it takes."""

from __future__ import annotations

import streamlit as st

from .. import render, render_skills
from ..scripted import QUESTIONS
from ..types import ServerView, TurnView
from ..ui import parts
from ..ui.session import ask, state, view, workspace
from ..ui.view import Node, button, h, icon

EXAMPLE_TOOLS = (
    "search_books",
    "list_loans",
    "renew_loan",
    "cancel_hold",
    "cover_image",
    "yearly_report",
    "check_shelves",
)


def page() -> None:
    space = workspace()
    servers = space.servers()
    turns = space.turns()
    with st.container(key="thread"):
        parts.notice()
        parts.loose_questions()
        if not servers and not turns:
            _first_run()
        elif not turns:
            _connected(servers)
        for number, turn in enumerate(turns):
            _turn(number, turn, {v.server.name: v for v in servers}, last=number == len(turns) - 1)
        if not space.answering:
            view(render_skills.offered(len(space.offered_skills())), "skills-told")
    if turns:
        _actions()
    # A key that changes with the panel would make a new, empty message box. The style looks for the panel instead.
    with st.bottom, st.container(key="composer"):
        _composer(bool(servers), bool(turns))
    parts.panel()


def _turn(number: int, turn: TurnView, servers: dict[str, ServerView], last: bool) -> None:
    space = workspace()
    asking = frozenset(a.call_id for a in space.asks() if a.call_id)
    selected = state.open[1] if state.open and state.open[0] == "call" else None
    steps = render.trace(turn, servers, selected, asking)
    view(h("div", {"class": "turn"}, render.question(turn), steps), f"turn-{number}")
    if turn.texts:
        with st.container(key=f"say-{number}"):
            st.markdown(render.answer("\n\n".join(turn.texts)))
    if last and turn.status == "running":
        mine = {step.id for step in turn.steps}
        for item in space.asks():
            if item.call_id in mine:
                parts.question(item)
    view(_ending(turn, last), f"end-{number}")


def _ending(turn: TurnView, last: bool) -> Node | None:
    note = None
    if turn.status == "failed":
        note = h(
            "div",
            {"class": "notice"},
            icon("destroy"),
            h(
                "span",
                {},
                h("b", {}, "This turn failed. "),
                "The app did not try again.\n",
                render.clip(turn.error or "", 1000),
            ),
        )
    elif turn.status == "stopped":
        note = h("p", {"class": "quiet"}, "Stopped.")
    elif turn.status == "done" and not turn.texts:
        note = h("p", {"class": "quiet"}, "The model sent an empty answer.")
    elif turn.status == "running" and not turn.texts and not turn.steps:
        note = h("p", {"class": "quiet"}, "Starting")
    size = sum(map(len, turn.texts)) + 100_000 * len(turn.steps)
    return h("div", {"class": "end", "follow": f"{turn.id}-{turn.status}-{size}" if last else None}, note)


def _actions() -> None:
    space = workspace()
    with st.container(horizontal=True, horizontal_alignment="right", key="chat-actions"):
        st.download_button(
            "Export", space.export, "mcp-playground.json", "application/json", type="tertiary", on_click="ignore"
        )
        st.button("Clear", type="tertiary", on_click=space.clear, key="clear")


def _composer(connected: bool, started: bool) -> None:
    space = workspace()
    if space.answering:
        view(h("div", {"class": "stop"}, button("btn", ["stop"], h("i", {"class": "square"}), "Stop")), "stop")
    elif state.attached:
        view(render.attached(state.attached, space.server(state.attached.server)), "attached")
    off = not connected and not started
    if state.refused:
        state.message, state.refused = state.refused, None
    st.chat_input(
        "Connect a server first" if off else "Ask something that needs a tool",
        key="message",
        on_submit=lambda: ask(state.message or ""),
        disabled=off or space.answering,
    )


def _connected(servers: list[ServerView]) -> None:
    ready = [v for v in servers if v.status == "ready"]
    if not ready:
        starting = any(v.status == "connecting" for v in servers)
        text = "Starting the server" if starting else "No server is connected"
        about = "This can take a moment." if starting else "Select a server on the left to see why, or to connect it."
        view(
            h(
                "div",
                {"class": "connected"},
                render.tile(servers[-1]),
                h("div", {}, h("b", {}, text), h("p", {}, about)),
            ),
            "ready",
        )
        return
    names = ", ".join(v.server.name for v in ready)
    tools = sum(len(v.tools) for v in ready)
    see = button("btn soft", ["go", "tools"], icon("tools"), f"See {render.many(tools, 'tool')}")
    about = h("p", {}, "Ask a question below, or run a tool yourself.")
    card = h(
        "div",
        {"class": "connected"},
        render.tile(ready[-1]),
        h("div", {}, h("b", {}, f"{names} connected"), about),
        see,
    )
    tries = None
    if state.choice.provider == "demo" and any(v.example for v in ready):
        chips = tuple(button("try", ["question", q], q) for q in QUESTIONS)
        tries = h(
            "div", {"class": "tries"}, h("p", {"class": "quiet"}, "The scripted demo knows these questions:"), chips
        )
    view(h("div", {}, card, tries), "ready")


def _first_run() -> None:
    def way(act: list[str], picture: str, title: str, text: str) -> Node:
        label = h("span", {}, h("b", {}, title), h("small", {}, text))
        return button("", act, icon(picture), label, icon("chevron"))

    commands = workspace().rules.allow_stdio
    stdio = (
        way(["add", "stdio"], "command", "Run a command", "A server on this computer, over stdio") if commands else None
    )
    more = "Playwright MCP. You check the filled in command first. Needs Node.js and Chrome."
    browser = way(["browser"], "play", "Give the model a browser", more) if commands else None
    lead = h(
        "div",
        {"class": "lead"},
        h("span", {"class": "tile s-0"}, icon("library")),
        h(
            "div",
            {},
            h("b", {}, "Library desk, the example server"),
            h("small", {}, f"{len(EXAMPLE_TOOLS)} tools over stdio. Included, no key needed."),
        ),
        button("btn primary", ["example"], "Start example"),
        h("div", {"class": "names"}, tuple(h("code", {}, name) for name in EXAMPLE_TOOLS)),
    )
    http = way(["add", "http"], "web", "Connect to a URL", "A remote server, over Streamable HTTP")
    about = "Run a server's tools yourself, or let a model use them while you watch each step."
    title = h("h1", {}, "What would you like to connect?")
    view(
        h("div", {"class": "first"}, title, h("p", {}, about), lead, h("div", {"class": "pair"}, stdio, http, browser)),
        "first",
    )
