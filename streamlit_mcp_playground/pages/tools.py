"""Run a tool by hand."""

from __future__ import annotations

import json

import streamlit as st

from .. import forms, render
from ..types import ServerView, ToolInfo
from ..ui import form, parts
from ..ui.session import pressed, run_tool, state, view, workspace
from ..ui.view import h, icon


def page() -> None:
    space = workspace()
    servers = [v for v in space.servers() if v.status == "ready" and v.tools]
    if not servers:
        parts.notice()
        parts.loose_questions()
        parts.nothing("tools")
        return parts.panel()
    server, tool = _selected(servers)
    left, right = st.columns([3, 7], gap="small")
    with left, st.container(key="list"):
        needle = st.text_input("Filter tools", placeholder="Filter tools", label_visibility="collapsed", key="filter")
        view(render.tool_list(servers, needle.strip().lower(), (server.server.name, tool.name)), "tool-list")
    with right, st.container(key="work"):
        parts.notice()
        parts.loose_questions()
        _form(server, tool)
        _outcome(server, tool)
    return parts.panel()


def _selected(servers: list[ServerView]) -> tuple[ServerView, ToolInfo]:
    for view_ in servers:
        for tool in view_.tools:
            if state.tool == (view_.server.name, tool.name):
                return view_, tool
    return servers[0], servers[0].tools[0]


def _form(server: ServerView, tool: ToolInfo) -> None:
    key = f"arg|{server.server.name}|{tool.name}"
    schema = tool.input_schema
    fields = forms.fields(schema)
    as_json = state.json or forms.needs_json(schema)
    problems: list[str] = []
    with st.container(key="form"):
        view(render.tool_head(tool, server), "tool-head")
        if as_json:
            text = form.json_editor(key)
            values, problems = forms.parse(text)
        else:
            entered = form.draw(fields, key)
            values, problems = forms.arguments(fields, entered)
            if not fields:
                view(h("p", {"class": "quiet"}, "This tool has no arguments."), "no-arguments")
        with st.container(horizontal=True, key="form-actions"):
            running = _last(server, tool)
            busy = running is not None and running.status in {"running", "waiting"}
            run = pressed("Run tool", "run-tool", (key, as_json), busy, "primary")
            if not forms.needs_json(schema):
                st.button(
                    "Edit as form" if as_json else "Edit as JSON",
                    type="tertiary",
                    key="switch",
                    on_click=_switch,
                    args=(key, fields),
                )
        if run:
            problems = problems or forms.check(values, schema)
            if not problems:
                run_tool(server.server.name, tool, values)
                st.rerun()
            view(h("p", {"class": "notice"}, icon("destroy"), "\n".join(problems)), "problems")


def _switch(key: str, fields: list[forms.Field]) -> None:
    """To the JSON editor with what is in the form, or back to the form with what is in the editor."""
    state.notice = None
    if not state.json:
        values, _ = forms.arguments(fields, form.read(fields, key))
        form.set_json(key, json.dumps(values, indent=2, ensure_ascii=False))
        state.json = True
        return
    values, problems = forms.parse(form.get_json(key))
    if problems:
        state.notice = problems[0]
    elif lost := form.write(fields, key, values):
        state.notice = f"The form cannot show {lost}. Change it, or stay with JSON."
    else:
        state.json = False


def _last(server: ServerView, tool: ToolInfo):
    return workspace().call(state.last.get((server.server.name, tool.name), ""))


def _outcome(server: ServerView, tool: ToolInfo) -> None:
    call = _last(server, tool)
    if call is None:
        return
    asks = [ask for ask in workspace().asks() if ask.call_id == call.id]
    for ask in asks:
        parts.question(ask)
    if call.status != "waiting":
        view(render.outcome(call, asking=bool(asks)), "out")
