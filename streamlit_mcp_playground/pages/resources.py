"""Read the resources of a server."""

from __future__ import annotations

import re
from urllib.parse import quote

import streamlit as st

from .. import render
from ..forms import Field
from ..types import ResourceInfo, ServerView
from ..ui import form, parts
from ..ui.session import pressed, refused, state, view, workspace
from ..ui.view import h, icon

NAMES = re.compile(r"\{([+#./;?&]?)([^{}]+)\}")


def page() -> None:
    space = workspace()
    servers = [v for v in space.servers() if v.status == "ready" and v.resources]
    if not servers:
        parts.notice()
        parts.loose_questions()
        parts.nothing("resources")
        return parts.panel()
    server, item = _selected(servers)
    left, right = st.columns([4, 6], gap="small")
    with left, st.container(key="list"):
        view(render.resource_list(servers, (server.server.name, item.uri)), "resource-list")
    with right, st.container(key="work"):
        parts.notice()
        parts.loose_questions()
        _read(server, item)
    return parts.panel()


def _selected(servers: list[ServerView]) -> tuple[ServerView, ResourceInfo]:
    for server in servers:
        for item in server.resources:
            if state.resource == (server.server.name, item.uri):
                return server, item
    return servers[0], servers[0].resources[0]


def names(template: str) -> list[str]:
    """The names in a template such as `books/{isbn}` or `{?page,size*}`."""
    found = [n.split(":")[0].rstrip("*").strip() for _, group in NAMES.findall(template) for n in group.split(",")]
    return list(dict.fromkeys(n for n in found if n))


def needed(template: str) -> list[str]:
    """The names without which the address makes no sense: all, except those after a `?` or `&`."""
    return names("".join(m[0] for m in NAMES.finditer(template) if m[1] not in {"?", "&"}))


def expand(template: str, values: dict[str, str]) -> str:
    """Fill in a template, by RFC 6570 for plain text values."""

    def one(match: re.Match[str]) -> str:
        kind, found = match[1], []
        safe = ":/?#[]@!$&'()*+,;=" if kind in {"+", "#"} else ""
        for part in match[2].split(","):
            name, _, length = part.strip().rstrip("*").partition(":")
            if value := values.get(name):
                found.append((name, quote(value[: int(length)] if length.isdigit() else value, safe=safe)))
        if not found:
            return ""
        if kind in {"?", "&", ";"}:
            joined = (";" if kind == ";" else "&").join(f"{n}={v}" for n, v in found)
        else:
            joined = {".": ".", "/": "/"}.get(kind, ",").join(v for _, v in found)
        return ("" if kind == "+" else kind) + joined

    return NAMES.sub(one, template)


def _read(server: ServerView, item: ResourceInfo) -> None:
    space = workspace()
    name = server.server.name
    problem = None
    with st.container(key="form"):
        view(render.item_head(server, item.name, item.uri, item.description), "resource-head")
        entered = {}
        if item.template:
            entered = form.draw([Field(n, "text", False) for n in names(item.uri)], f"res|{name}|{item.uri}")
        with st.container(horizontal=True, key="form-actions"):
            if pressed("Read", "read", (name, item.uri), type="primary"):
                missing = [n for n in needed(item.uri) if not entered.get(n)] if item.template else []
                if missing:
                    problem = f"{missing[0]} is required."
                else:
                    uri = expand(item.uri, {n: v or "" for n, v in entered.items()}) if item.template else item.uri
                    state.notice = None
                    state.last["resource", name, item.uri] = refused(lambda: space.read(name, uri))
                    st.rerun()
        if problem:
            view(h("p", {"class": "notice"}, icon("destroy"), problem), "problems")
    if fetch := space.fetched(state.last.get(("resource", name, item.uri))):
        view(render.fetched(fetch, prompt=False), "fetched")
