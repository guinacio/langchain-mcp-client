"""See the skills of a server, read their files, and decide which ones the model may use."""

from __future__ import annotations

import streamlit as st

from .. import render, render_skills, skills
from ..types import ServerView, SkillInfo
from ..ui import parts
from ..ui.session import pressed, refused, state, view, workspace
from ..ui.view import h, icon


def page() -> None:
    space = workspace()
    servers = [v for v in space.servers() if v.status == "ready" and v.has_skills]
    if not servers:
        parts.notice()
        parts.loose_questions()
        parts.nothing("skills")
        return parts.panel()
    found = _selected(servers)
    left, right = st.columns([4, 6], gap="small")
    with left, st.container(key="list"):
        view(render_skills.skill_list(servers, (found[0].server.name, found[1].uri) if found else None), "skill-list")
        _look_up(servers)
    with right, st.container(key="work"):
        parts.notice()
        parts.loose_questions()
        if found:
            _skill(*found)
    return parts.panel()


def _selected(servers: list[ServerView]) -> tuple[ServerView, SkillInfo] | None:
    pairs = [(server, info) for server in servers for info in server.skills]
    return next((p for p in pairs if state.skill == (p[0].server.name, p[1].uri)), pairs[0] if pairs else None)


def _skill(server: ServerView, info: SkillInfo) -> None:
    space = workspace()
    name = server.server.name
    key = (name, info.uri)
    with st.container(key="form"):
        view(render_skills.head(server, info), "skill-head")
        held = space.shelf.held.get(key)
        if key in space.shelf.off:
            now = "The model is not told about it"
        elif held is not None and skills.key(held) != skills.key(info):
            now = "Loaded, but the server changed it since. The model has to load it again."
        elif held is not None:
            now = "Loaded"
        elif space.shelf.allowed.get(key) == skills.key(info):
            now = "Allowed"
        else:
            now = "Not loaded. The model asks you first."
        view(render_skills.about(info, "It cannot be loaded" if info.dynamic else now), "skill-about")
        if not info.dynamic:
            switch = f"skill-on|{name}|{info.uri}"
            state[switch] = key not in space.shelf.off
            st.toggle(
                "The model may use it",
                key=switch,
                on_change=lambda: space.set_skill(name, info.uri, bool(state[switch])),
                help="When this is off, the model is not told about the skill and cannot load it.",
            )
    view(render_skills.files(name, info, state.skill_file if state.skill == key else None), "skill-files")
    last = state.last.get(("skill", name, info.uri))
    if state.skill == key and last and (last[1], last[2]) == (state.skill_file, skills.key(info)):
        if fetch := space.fetched(last[0]):
            view(render.fetched(fetch, prompt=False), "fetched")


def _look_up(servers: list[ServerView]) -> None:
    """A server can have a skill that it does not list. A person who knows the address can ask for it."""
    space = workspace()
    with st.container(key="skill-find"):
        names = [v.server.name for v in servers]
        uri = st.text_input("Look up a skill by its address", key="skill-uri", placeholder="skill://name/SKILL.md")
        server = st.selectbox("Server", names, key="skill-server") if len(names) > 1 else names[0]
        if pressed("Look up", "skill-look", server) and uri.strip():
            state.notice = None
            state.last["skill-find"] = (server, uri.strip(), refused(lambda: space.find_skill(server, uri.strip())))
            st.rerun()
        if last := state.last.get("skill-find"):
            fetch = space.fetched(last[2])
            if fetch and fetch.status == "error":
                view(h("p", {"class": "notice"}, icon("destroy"), render.clip(fetch.error or "", 600)), "skill-found")
            elif fetch and fetch.status == "done":
                state.skill, state.skill_file = (last[0], last[1]), None
                del state.last["skill-find"]
                st.rerun()
