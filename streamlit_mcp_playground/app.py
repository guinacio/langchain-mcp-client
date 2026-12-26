"""The page setup that every run of the app starts with."""

from __future__ import annotations

import streamlit as st

from .pages import chat, prompts, resources, skills, tools
from .ui import dialogs, frame
from .ui.session import start, state
from .ui.view import ASSETS, style

NAME = "MCP Playground"


def main() -> None:
    st.set_page_config(NAME, str(ASSETS / "icons" / "mark.svg"), layout="wide", initial_sidebar_state="locked")
    style()
    space = start()
    drawn = space.version
    functions = {
        "chat": chat.page,
        "tools": tools.page,
        "resources": resources.page,
        "prompts": prompts.page,
        "skills": skills.page,
    }
    pages = {
        name: st.Page(
            function, title=name.capitalize(), url_path="start" if name == "chat" else name, default=name == "chat"
        )
        for name, function in functions.items()
    }
    # Streamlit serves the first page at "/" only, whatever its path is.
    also = st.Page(lambda: st.switch_page(pages["chat"]), title="Chat", url_path="chat")
    page = st.navigation([*pages.values(), also], position="hidden")
    if page is also:
        page.run()
    if state.goto:
        target, state.goto = state.goto, None
        if target in pages:
            st.switch_page(pages[target])
    state.page = page.title.lower()
    frame.sidebar()
    frame.nav(state.page)
    page.run()
    if state.adding:
        dialogs.server_dialog()
    elif state.setup:
        dialogs.model_dialog()
    frame.heart(space, drawn)
