"""Parts that several pages share: questions, the side panel, the empty page."""

from __future__ import annotations

import streamlit as st

from .. import forms, render
from ..types import Answer, Ask
from . import form
from .session import state, view, workspace
from .view import button, h, icon


def notice() -> None:
    if state.notice:
        view(h("p", {"class": "notice"}, icon("destroy"), state.notice), "notice")


def question(ask: Ask) -> None:
    """One question that waits for the person."""
    space = workspace()
    server = space.server(ask.server)
    if ask.kind == "approval":
        return view(render.approval(ask, server), f"ask-{ask.id}")
    if ask.kind == "url":
        waits = server is not None and server.status == "needs_sign_in" and ask.call_id is None
        return view(render.visit(ask, server, sign_in=waits), f"ask-{ask.id}")
    with st.container(key=f"asked-{ask.id}"):
        view(render.asks_form(ask, server), f"ask-{ask.id}")
        found = forms.fields(ask.schema or {})
        values = form.draw(found, f"ask|{state.wid}|{ask.id}")
        problems: list[str] = []
        with st.container(horizontal=True, key=f"form-actions-{ask.id}"):
            if st.button("Send answer", type="primary", key=f"send-{ask.id}"):
                content, problems = forms.arguments(found, values)
                problems = problems or forms.check(content, ask.schema or {})
                if not problems:
                    space.answer(Answer(ask.id, "accept", content))
                    st.rerun()
            for action in ("decline", "cancel"):
                if st.button(action.capitalize(), key=f"{action}-{ask.id}"):
                    space.answer(Answer(ask.id, action))
                    st.rerun()
        if problems:
            view(h("p", {"class": "notice"}, icon("destroy"), "\n".join(problems)), f"problems-{ask.id}")
    return None


def loose_questions() -> None:
    """Questions that belong to a connection, not to one call. They appear on every page."""
    for ask in workspace().asks():
        if ask.call_id is None:
            question(ask)


def panel() -> None:
    """Details of one call or one server, beside the page."""
    if not state.open:
        return
    kind, key = state.open
    space = workspace()
    if kind == "call":
        call = space.call(key)
        asking = any(a.call_id == key for a in space.asks())
        node = render.call_panel(call, space.server(call.server), state.tab, asking) if call else None
    else:
        server = space.server(key)
        asked = (a for a in space.asks() if a.kind == "url" and a.server == key and a.call_id is None)
        node = render.server_panel(server, next(asked, None)) if server else None
    if node is None:
        state.open = None
        return
    with st.container(key="panel"):
        view(node, "panel-view")
        if kind == "call" and call and call.status in {"done", "error"}:
            download(call)


def download(call) -> None:
    """The whole result as a file. When it is one image or file, that file."""
    one = call.content[0] if len(call.content) == 1 and call.structured is None else None
    if one and one.data:
        name = (one.mime or "").partition("/")[2]
        ending = name if name.isalnum() and len(name) < 6 else "bin"
        st.download_button("Download file", one.data, f"{call.id}.{ending}", "application/octet-stream", key="download")
        return
    text = render.as_json(render.response(call, full=True))
    st.download_button("Download result", text, f"{call.id}.json", "application/json", key="download")


def nothing(what: str) -> None:
    space = workspace()
    ready = any(v.status == "ready" for v in space.servers())
    why = f"The connected servers have no {what}." if ready else "They appear when a server is connected."
    add = button("btn primary", ["add", "stdio" if space.rules.allow_stdio else "http"], "Add server")
    view(h("div", {"class": "nothing"}, icon("box"), h("h2", {}, f"No {what} yet"), h("p", {}, why), add), "none")
