"""Our one Streamlit component. It draws a tree of elements and reports clicks.

Python sends the tree as JSON, never as HTML. The browser makes each element with `createElement` and each text with
`createTextNode`, from a short list of allowed tags and attributes. So text from a server or a model cannot become
part of the page. The only HTML it reads is our own icons, which are files in this package.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

import streamlit as st

ASSETS = Path(__file__).parent.parent / "assets"


class Node:
    """One element. A value from a server is never a `Node`, so it can only become text."""

    __slots__ = ("attributes", "children", "tag")

    def __init__(self, tag: str, attributes: dict[str, Any], children: list[Node | str]) -> None:
        self.tag, self.attributes, self.children = tag, attributes, children

    def data(self) -> list[Any]:
        return [self.tag, self.attributes, *(c.data() if isinstance(c, Node) else c for c in self.children)]

    def text(self) -> str:
        """All text in it. Used by tests."""
        return " ".join(c.text() if isinstance(c, Node) else c for c in self.children)


def h(tag: str, attributes: dict[str, Any] | None = None, *children: Any) -> Node:
    """Make an element. `act` is what a click sends. `size` holds numbers for CSS, in percent.

    None is left out. A tuple is a group of children. Everything else that is not a `Node` becomes text.
    """
    flat: list[Node | str] = []
    for child in children:
        for item in child if isinstance(child, tuple) else (child,):
            if item is not None:
                flat.append(item if isinstance(item, Node) else str(item))
    return Node(tag, {k: v for k, v in (attributes or {}).items() if v is not None and v is not False}, flat)


def icon(name: str) -> Node:
    return Node("icon", {"name": name}, [])


def button(kind: str, act: list[Any], *children: Any, **attributes: Any) -> Node:
    return h("button", {"class": kind, "act": act, **attributes}, *children)


@lru_cache
def _script() -> str:
    icons = {path.stem: path.read_text(encoding="utf-8") for path in (ASSETS / "icons").glob("*.svg")}
    return (ASSETS / "view.js").read_text(encoding="utf-8").replace("__ICONS__", json.dumps(icons))


def style() -> None:
    st.html(ASSETS / "style.css")


def view(node: Node, key: str, on_act: Callable[[Any], None]) -> None:
    component = st.components.v2.component("mcp_view", js=_script(), isolate_styles=False)
    name = f"v-{key}"
    component(
        data={"tree": node.data(), "theme": st.context.theme.type},
        key=name,
        on_act_change=lambda: on_act(_clicked(name)),
    )


def _clicked(name: str) -> Any:
    """What was clicked in this part of the page.

    A click can stop a run halfway. Streamlit can then have the click, but not the (empty) state of the component, and
    it needs both. An empty state in its place gives the click back.
    """
    state = st.session_state
    try:
        return state[name].act
    except KeyError:
        state[name] = {}
        found = getattr(state[name], "act", None)
        del state[name]
        return found
