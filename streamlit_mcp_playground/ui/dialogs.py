"""The dialogs: add or edit a server, import a list, set up a model."""

from __future__ import annotations

from dataclasses import replace

import streamlit as st

from .. import models, render, server_list
from ..oauth import callback_address
from ..security import Refused, fingerprint, split_args
from ..types import HttpServer, ModelChoice, StdioServer
from .session import choose, close_dialog, new, pressed, state, view, workspace
from .view import Node, button, h, icon

AUTH = {"none": "Nothing", "bearer": "Bearer token", "header": "Custom header", "oauth": "OAuth"}


def _notice(text: str | None, key: str) -> None:
    if text:
        view(h("p", {"class": "notice"}, icon("destroy"), text), key)


def _way(key: str, picture: str, title: str, text: str) -> Node:
    on = str(state.adding == key).lower()
    label = h("span", {}, h("b", {}, title), h("small", {}, text))
    return button("", ["way", key], icon(picture), label, role="radio", **{"aria-checked": on})


def server_dialog() -> None:
    title = "Edit server" if state.editing else "Import servers" if state.adding == "import" else "Add server"
    st.dialog(title, width="medium", on_dismiss=close_dialog)(_server)()


def _server() -> None:
    if not state.adding:  # it is closing
        return None
    space = workspace()
    if state.adding == "import":
        return _import()
    if not state.editing and space.rules.allow_stdio:
        ways = (
            _way("stdio", "command", "Run a command", "On this computer, over stdio"),
            _way("http", "web", "Connect to a URL", "Streamable HTTP"),
        )
        view(h("div", {"class": "via", "role": "radiogroup", "aria-label": "How to connect"}, ways), "via")
    if state.adding == "stdio" and not space.rules.allow_stdio:
        _notice("Commands are off, because other computers can reach this app. You can connect to a URL.", "off")
        return None
    return _stdio() if state.adding == "stdio" else _http()


def _buttons(label: str, disabled: bool = False) -> bool:
    with st.container(horizontal=True, horizontal_alignment="right", key="dialog-actions"):
        if not state.editing and state.adding != "import" and not state.setup:
            if pressed("Import a list", "dialog-import", state.opened, type="tertiary"):
                state.adding = "import"
                st.rerun()  # the whole page, because the title of the dialog changes too
        if pressed("Cancel", "dialog-cancel", state.opened):
            close_dialog()
            st.rerun()
        return pressed(label, "dialog-ok", (label, state.opened), disabled, "primary")


def _add(server, secret: str | None = None) -> str | None:
    """Connect and close the dialog, or return why not."""
    try:
        workspace().add(server, secret, replaces=state.editing)
    except Refused as error:
        return str(error)
    if state.open and state.open[0] == "server":
        state.open = ("server", server.name.strip())
    close_dialog()
    st.rerun()


def _about_browser() -> Node:
    edge = h("code", {}, "--browser msedge")
    return h(
        "p",
        {"class": "quiet"},
        h("b", {}, "Playwright MCP gives the model a browser. It needs Node.js and Google Chrome on this computer."),
        " To use Microsoft Edge instead, add ",
        edge,
        " to the arguments. Nothing starts before you allow it. Copies of pages and pictures go to the folder below.",
    )


def _stdio() -> None:
    if state.suggested:
        view(_about_browser(), "about-browser")
    name, command = st.columns(2)
    name.text_input("Name", placeholder="notes", key=new("name"))
    command.text_input("Command", placeholder="uvx", key=new("command"))
    st.text_input("Arguments", placeholder="notes-server --folder ./notes", key=new("args"))
    env, cwd = st.columns(2)
    env.text_input(
        "Environment variables to pass",
        placeholder="NOTES_TOKEN",
        help="Names only, with spaces between them. The values come from where the app runs.",
        key=new("env"),
    )
    cwd.text_input("Folder", placeholder="Where the app runs", key=new("cwd"))
    problem = None
    server = None
    try:
        names = tuple(state[new("env")].replace(",", " ").split())
        folder = state[new("cwd")].strip() or None
        server = StdioServer(
            state[new("name")], state[new("command")].strip(), split_args(state[new("args")]), names, folder
        )
    except Refused as error:
        problem = str(error)
    # What the person sees here is what gets confirmed, not what was typed a moment ago.
    shown = state.get("reviewed")
    if server and server.command:
        view(_review(server), "review")
        state.reviewed = fingerprint(server)
    if _buttons("Allow and start", disabled=server is None) and server:
        if not server.command:
            problem = "Enter a command."
        elif shown != fingerprint(server):
            problem = "The command has changed. Check it again."
        else:
            workspace().confirm(server)
            problem = _add(server)
    _notice(problem, "problem")


def _review(server: StdioServer) -> Node:
    gets = (
        (tuple(_joined([h("code", {}, name) for name in server.env_names])), " and basics")
        if server.env_names
        else ("basics",)
    )
    where = (
        (" It starts in the folder ", h("code", {}, render.visible(server.cwd, lines=False)), ".") if server.cwd else ()
    )
    return h(
        "div",
        {"class": "review"},
        h("b", {}, icon("shield"), "Check this command before you allow it"),
        h("code", {"class": "line"}, render.command(server)),
        h(
            "p",
            {},
            "It runs with your permissions and without a sandbox. It receives ",
            *gets,
            " like ",
            h("code", {}, "PATH"),
            ".",
            *where,
        ),
    )


def _joined(nodes: list[Node]) -> list[Node | str]:
    return [part for i, node in enumerate(nodes) for part in ([", "] if i else []) + [node]]


def _http() -> None:
    space = workspace()
    now = space.server(state.editing) if state.editing else None
    if now and now.status == "needs_sign_in":
        view(h("p", {"class": "quiet"}, "This server asks for a sign-in. Choose the way below."), "sign-in-about")
    name, auth = st.columns(2)
    name.text_input("Name", placeholder="docs", key=new("name"))
    kinds = [k for k in AUTH if k != "oauth" or not space.rules.shared]
    kind = auth.selectbox("Sign in with", kinds, format_func=AUTH.get, key=new("auth"))
    st.text_input("Address", placeholder="https://example.com/mcp", key=new("url"))
    header = client = secret = None
    if kind == "bearer":
        secret = st.text_input(
            "Token", type="password", key=new("secret"), help="Kept in memory for this session only."
        )
    elif kind == "header":
        left, right = st.columns(2)
        header = left.text_input("Header", placeholder="X-Api-Key", key=new("header"))
        secret = right.text_input(
            "Value", type="password", key=new("secret"), help="Kept in memory for this session only."
        )
    elif kind == "oauth":
        client = st.text_input(
            "Client ID",
            placeholder="Only if the server needs one",
            help=f"Most servers do not need this. If yours does, register the address {callback_address()} there.",
            key=new("client"),
        )
    problem = None
    if _buttons("Connect"):
        server = HttpServer(
            state[new("name")],
            state[new("url")].strip(),
            kind,
            (header or "").strip() or None,
            (client or "").strip() or None,
        )
        problem = _add(server, secret)
    _notice(problem, "problem")


def _import() -> None:
    view(
        h(
            "p",
            {"class": "quiet"},
            'A JSON file with an "mcpServers" list. Nothing starts by itself. You check each server first.',
        ),
        "import-about",
    )
    file = st.file_uploader("File", type="json", key=new("file"), label_visibility="collapsed", max_upload_size=1)
    notes: list[str] = []
    servers = []
    problem = None
    if file:
        try:
            servers, notes = server_list.load(file.getvalue().decode("utf-8", errors="replace"))
        except Refused as error:
            problem = str(error)
    if servers:
        view(
            h(
                "div",
                {"class": "imported"},
                render.fields({s.name: s.url if isinstance(s, HttpServer) else render.command(s) for s in servers}),
            ),
            "import-list",
        )
    if notes:
        view(h("p", {"class": "notice"}, icon("destroy"), "\n".join(notes)), "import-notes")
    if _buttons("Add to the list", disabled=not servers):
        try:
            for server in servers:
                workspace().list_only(server)
            close_dialog()
            st.rerun()
        except Refused as error:
            problem = str(error)
    _notice(problem, "problem")


# Model --------------------------------------------------------------------------------------------------------


def model_dialog() -> None:
    label = models.PROVIDERS[state.setup].label
    st.dialog(label, width="small", on_dismiss=close_dialog)(_model)()


def _model() -> None:
    provider = state.setup
    space = workspace()
    known = models.PROVIDERS[provider]
    choice: ModelChoice = state.choices.get(provider) or ModelChoice(provider)
    if known.env:
        source = models.key_source(provider, None, space.rules)
        typed = st.text_input(
            "API key",
            type="password",
            value=choice.key or "",
            placeholder=f"From {source}" if source else "Required",
            help="Kept in memory for this session only. It goes to the provider and nowhere else.",
            key=f"key-{provider}",
        )
        choice = replace(choice, key=typed.strip() or None)
        ready = bool(choice.key or source)
    else:
        if not space.rules.shared:
            address = st.text_input(
                "Address", choice.base_url or models.ollama_url(ModelChoice("ollama"), space.rules), key="ollama-url"
            )
            choice = replace(choice, base_url=address.strip() or None)
        ready = True
    # The list or the error for each address and key. An error stays, so that a wrong key is not sent again and again.
    listed: dict[tuple, list[str] | str] = state.setdefault("listed", {})
    where = (provider, choice.key, choice.base_url)
    if ready and where not in listed:
        with st.spinner("Asking for the list of models"):
            try:
                listed[where] = models.list_models(choice, space.rules)
            except Refused as error:
                listed[where] = str(error)
    found = listed.get(where, [])
    options, problem = ([], found) if isinstance(found, str) else (found, None)
    if choice.model and choice.model not in options:
        options = [choice.model, *options]
    model = st.selectbox(
        "Model",
        options,
        index=options.index(choice.model) if choice.model in options else None,
        placeholder="Choose, or type a name",
        accept_new_options=True,
        key=f"model-{provider}",
        disabled=not ready,
    )
    if _buttons("Use this model", disabled=not (ready and model)):
        choose(replace(choice, model=model.strip()))
        close_dialog()
        st.rerun()
    _notice(problem, "problem")
