"""Fill in a prompt of a server, look at it, and send it to the chat."""

from __future__ import annotations

import streamlit as st

from .. import render
from ..forms import Field, arguments
from ..types import PromptInfo, ServerView
from ..ui import form, parts
from ..ui.session import pressed, refused, state, view, workspace
from ..ui.view import h, icon


def page() -> None:
    space = workspace()
    servers = [v for v in space.servers() if v.status == "ready" and v.prompts]
    if not servers:
        parts.notice()
        parts.loose_questions()
        parts.nothing("prompts")
        return parts.panel()
    server, item = _selected(servers)
    left, right = st.columns([4, 6], gap="small")
    with left, st.container(key="list"):
        view(render.prompt_list(servers, (server.server.name, item.name)), "prompt-list")
    with right, st.container(key="work"):
        parts.notice()
        parts.loose_questions()
        _fill(server, item)
    return parts.panel()


def _selected(servers: list[ServerView]) -> tuple[ServerView, PromptInfo]:
    for server in servers:
        for item in server.prompts:
            if state.prompt == (server.server.name, item.name):
                return server, item
    return servers[0], servers[0].prompts[0]


def _fill(server: ServerView, item: PromptInfo) -> None:
    space = workspace()
    name = server.server.name
    problems: list[str] = []
    fields = [Field(a.name, "text", a.required, a.description) for a in item.arguments]
    with st.container(key="form"):
        view(render.item_head(server, item.title, item.name, item.description), "prompt-head")
        entered = form.draw(fields, f"prompt|{name}|{item.name}")
        with st.container(horizontal=True, key="form-actions"):
            if pressed("Preview", "preview", (name, item.name), type="primary"):
                values, problems = arguments(fields, entered)
                if not problems:
                    state.notice = None
                    state.last["prompt", name, item.name] = refused(lambda: space.fill_prompt(name, item.name, values))
                    st.rerun()
        if problems:
            view(h("p", {"class": "notice"}, icon("destroy"), "\n".join(problems)), "problems")
    if fetch := space.fetched(state.last.get(("prompt", name, item.name))):
        view(render.fetched(fetch, prompt=True), "fetched")
