"""What stays around every page: the sidebar, the page switch, and the part that keeps the page up to date."""

from __future__ import annotations

import time

import streamlit as st

from .. import models, server_list
from ..render import server_row
from ..workspaces import Workspace
from .session import POLICIES, open_setup, state, view, workspace
from .view import button, h, icon

PAGES = ("chat", "tools", "resources", "prompts", "skills")
HEARTBEAT = 30.0
LOOK = 0.4


def sidebar() -> None:
    space = workspace()
    servers = space.servers()
    with st.sidebar:
        way = "stdio" if space.rules.allow_stdio else "http"
        add = button("", ["add", way], icon("plus"), "Add", **{"aria-label": "Add server"})
        rows = tuple(server_row(v, state.open == ("server", v.server.name)) for v in servers)
        view(
            h(
                "div",
                {},
                h("div", {"class": "brand"}, icon("mark"), h("b", {}, "MCP Playground")),
                h("h2", {"class": "side"}, "Servers", add),
                h("ul", {"class": "servers"}, rows or h("li", {"class": "none"}, "None connected yet")),
            ),
            "servers",
        )
        own = [v.server for v in servers if not v.example]
        if own:
            with st.container(key="save-list"):
                text = server_list.dump(own)
                st.download_button("Save list", text, "mcp-servers.json", "application/json", type="tertiary")
        with st.container(key="session"):
            _model()
            _policy()


def _model() -> None:
    labels = {name: provider.label for name, provider in models.PROVIDERS.items()}

    def changed() -> None:
        wanted = state[key]
        if wanted not in labels:
            return
        if wanted == "demo" or wanted in state.choices:
            state.choice = state.choices.get(wanted) or models.ModelChoice()
        else:
            open_setup(wanted)

    # A new key after each dialog. With the old one, a late message of the browser could open the dialog again.
    key = f"provider-{state.opened}"
    # The box always shows the model in use, also after the dialog was closed without a choice.
    if not state.setup:
        state[key] = state.choice.provider
    st.selectbox("Model", list(labels), format_func=labels.get, key=key, on_change=changed)
    if state.choice.provider != "demo":
        name = h("span", {"title": state.choice.model}, state.choice.model)
        view(h("div", {"class": "chosen"}, name, button("link", ["setup"], "Change")), "model-settings")


def _policy() -> None:
    space = workspace()

    def changed() -> None:
        workspace().policy = state.policy

    if "policy" not in state:
        state.policy = space.policy
    about = (
        "With Ask unless read only, a read only tool runs without a question, and it can still send data out, "
        "for example in an address that it reads. The mark comes from the server, which can be wrong or lie. "
        "Choose Always ask to see every call first."
    )
    st.selectbox(
        "Before a tool runs", list(POLICIES), format_func=POLICIES.get, key="policy", on_change=changed, help=about
    )
    space.policy = state.policy


def nav(here: str) -> None:
    space = workspace()
    ready = [v for v in space.servers() if v.status == "ready"]
    counts = {
        "tools": sum(len(v.tools) for v in ready),
        "resources": sum(len(v.resources) for v in ready),
        "prompts": sum(len(v.prompts) for v in ready),
        "skills": sum(len(v.skills) for v in ready),
    }
    waits = {_page_of(a.call_id) for a in space.asks() if a.call_id}
    tabs = tuple(
        button(
            "",
            ["go", page],
            icon(page),
            page.capitalize(),
            h("i", {"class": "waits", "title": "A question waits for you"}) if page in waits and page != here else None,
            h("span", {}, counts[page]) if counts.get(page) else None,
            **{"aria-current": "page" if page == here else None},
        )
        for page in PAGES
    )
    view(h("nav", {"class": "top"}, h("div", {}, tabs)), "nav")


def _page_of(call_id: str) -> str:
    call = workspace().call(call_id)
    return "tools" if call and call.caller == "person" else "chat"


def heart(space: Workspace, drawn: int) -> None:
    """Tell the workspace that the page is open, and draw again when something changed.

    The work runs on the background loop. This is the only thing on the page that repeats. `drawn` is the version of
    the workspace before this run read it, so a change during the run is not missed.
    """
    busy = space.busy
    first = True

    @st.fragment(run_every=LOOK if busy else HEARTBEAT)
    def beat() -> None:
        nonlocal first
        inside, first = first, False
        now = workspace()  # also tells the workspace that the page is open
        # The browser looks at this mark. When it stops changing, `view.js` asks for a new run.
        view(h("i", {"beat": [LOOK if busy else HEARTBEAT, time.monotonic()]}), "beat")
        if state.adding or state.setup:
            return  # a new run would take the focus and the text from a field of the dialog
        if inside and busy:
            return  # the next tick is soon. Drawing again at once would never pause.
        moving = now.answering and not now.asks() and state.page == "chat"
        if now is not space or now.version != drawn or moving:
            st.rerun()

    beat()
