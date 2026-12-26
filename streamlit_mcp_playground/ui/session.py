"""The state of one page session, and what each click does. No drawing here."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import streamlit as st

from .. import render, skills
from ..security import Refused, Rules
from ..types import Answer, HttpServer, ModelChoice, Policy, Server, ToolInfo
from ..workspaces import Runtime, Workspace, browser_example
from .view import Node
from .view import view as draw

state = st.session_state
POLICIES: dict[Policy, str] = {
    "unless_read_only": "Ask unless read only",
    "always": "Always ask",
    "never": "Never ask",
}
PRESS_COUNTS = 10.0  # seconds
DEFAULTS: dict[str, Any] = {
    "open": None,  # ("call", id) or ("server", name): what the side panel shows
    "tab": "request",
    "tool": None,  # (server, name)
    "resource": None,
    "prompt": None,
    "skill": None,  # (server, address)
    "skill_file": None,  # the path of the file that is shown
    "last": {},  # the last call or read for each (server, name)
    "attached": None,
    "goto": None,
    "adding": None,  # "stdio", "http" or "import" while the dialog is open
    "opened": 0,  # goes up when a dialog opens or closes, and is part of the keys of its fields
    "editing": None,  # the name of the server that the dialog changes
    "suggested": False,  # the dialog was opened with the browser example filled in
    "setup": None,  # the provider whose dialog is open
    "choice": ModelChoice(),
    "choices": {},  # settings of the providers in this session
    "notice": None,
    "saved": {},  # values of form fields, so they survive a change of page
    "json": False,
    "refused": None,  # a question that was not sent. It goes back into the message box.
}


@st.cache_resource(show_spinner=False)
def runtime() -> Runtime:
    from streamlit import config

    return Runtime(Rules.read(config.get_option("server.address"), config.get_option("server.allowedHosts") or []))


def start() -> Workspace:
    if "wid" not in state:
        state.wid = runtime().new_id()
    for key, value in DEFAULTS.items():
        if key not in state:
            state[key] = dict(value) if isinstance(value, dict) else value
    space = workspace()
    if state.setdefault("made", space.mark) != space.mark:
        # The page was away for so long that its workspace was closed. What it still points to is gone.
        state.made = space.mark
        state.last, state.open = {}, None
        state.notice = "The page was away for too long, so its session ended. The servers and the chat are closed."
    return space


def workspace() -> Workspace:
    return runtime().workspace(state.wid)


def view(node: Node | None, key: str) -> None:
    if node is not None:
        draw(node, key, act)


def refused(work: Callable[[], Any]) -> Any:
    """Run a command. When a rule does not allow it, keep the reason for the page."""
    try:
        return work()
    except Refused as error:
        state.notice = str(error)
    except TimeoutError:
        state.notice = "This takes longer than expected. Look at the server list in a moment."
    return None


# Clicks -------------------------------------------------------------------------------------------------------


def act(command: Any) -> None:
    """Every click on our own component ends here. The command is [verb, *arguments]."""
    if not isinstance(command, list) or not command or not all(isinstance(part, str) for part in command):
        return
    verb, *arguments = command
    if verb == "look":
        return  # only a new run, see `heart`
    if (handler := ACTIONS.get(verb)) and len(arguments) == handler.__code__.co_argcount:
        state.notice = None
        handler(*arguments)


def _go(page: str) -> None:
    state.goto = page
    if page != "chat" and state.open and state.open[0] == "call" and _is_model_call(state.open[1]):
        state.open = None


def _is_model_call(call_id: str) -> bool:
    call = workspace().call(call_id)
    return call is not None and call.caller == "model"


def _toggle(kind: str, key: str) -> None:
    state.open = None if state.open == (kind, key) else (kind, key)


def _close() -> None:
    state.open = None


def _tab(name: str) -> None:
    state.tab = name if name in {"request", "response", "task"} else "request"


def _tool(server: str, name: str) -> None:
    state.tool = (server, name)
    state.json = False


def _resource(server: str, uri: str) -> None:
    state.resource = (server, uri)


def _prompt(server: str, name: str) -> None:
    state.prompt = (server, name)


def _skill(server: str, uri: str) -> None:
    state.skill, state.skill_file = (server, uri), None


def _skill_file(server: str, uri: str, path: str) -> None:
    """Read one file of a skill for the person."""
    state.skill, state.skill_file = (server, uri), path
    info = workspace().skill(server, uri)
    fetch = refused(lambda: workspace().read_skill_file(server, uri, path))
    # The read is for this file of this entry. When the server changes the skill, the page does not show it any more.
    state.last["skill", server, uri] = (fetch, path, skills.key(info) if info else "")


def _see_skill(server: str, uri: str) -> None:
    _skill(server, uri)
    state.goto = "skills"


def _use(call_id: str) -> None:
    if call := workspace().call(call_id):
        state.attached, state.goto, state.open = render.attach_call(call), "chat", None


def _use_fetch(fetch_id: str) -> None:
    if fetch := workspace().fetched(fetch_id):
        state.attached, state.goto, state.open = render.attach_fetch(fetch), "chat", None


def _send(fetch_id: str) -> None:
    if workspace().answering:
        return  # the second half of a double click
    fetch = workspace().fetched(fetch_id)
    if fetch:
        refused(lambda: workspace().ask_prompt(fetch, state.choice))
        if not state.notice:
            state.goto = "chat"


def _detach() -> None:
    state.attached = None


def _answer(ask_id: str, action: str) -> None:
    if action in {"accept", "decline", "cancel"}:
        workspace().answer(Answer(ask_id, action))  # type: ignore[arg-type]


def _question(text: str) -> None:
    if not workspace().answering:  # not for the second half of a double click
        ask(text)


def _example() -> None:
    if not any(v.example for v in workspace().servers()):
        refused(workspace().add_example)


def _add(way: str) -> None:
    open_dialog(way if way in {"stdio", "http", "import"} else "stdio")


def _browser() -> None:
    """Fill in the dialog. Nothing starts, the person checks the command first."""
    if workspace().rules.allow_stdio:
        open_dialog("stdio", browser_example(), suggested=True)


def _way(way: str) -> None:
    state.adding = way if way in {"stdio", "http", "import"} else "stdio"


def _edit(name: str) -> None:
    if view := workspace().server(name):
        open_dialog("http" if isinstance(view.server, HttpServer) else "stdio", view.server)


def _sign_in(name: str) -> None:
    """Show the open question of this server. Without one, the settings need a token."""
    if any(a.kind == "sign_in" and a.server == name for a in workspace().asks()):
        state.open = ("server", name)
    else:
        _edit(name)


def _connect(name: str) -> None:
    """Start a server of the list again. A command that was not confirmed yet needs the dialog."""
    refused(lambda: workspace().reconnect(name))
    if state.notice:
        state.notice = None
        _edit(name)


def _remove(name: str) -> None:
    workspace().remove(name)
    state.open = None


ACTIONS: dict[str, Callable[..., None]] = {
    "go": _go,
    "call": lambda call_id: _toggle("call", call_id),
    "server": lambda name: _toggle("server", name),
    "close": _close,
    "tab": _tab,
    "tool": _tool,
    "resource": _resource,
    "prompt": _prompt,
    "skill": _skill,
    "skill_file": _skill_file,
    "see_skill": _see_skill,
    "use": _use,
    "use_fetch": _use_fetch,
    "send": _send,
    "detach": _detach,
    "answer": _answer,
    "question": _question,
    "add": _add,
    "browser": _browser,
    "way": _way,
    "edit": _edit,
    "sign_in": _sign_in,
    "connect": _connect,
    "remove": _remove,
    "example": _example,
    "disconnect": lambda name: workspace().disconnect(name),
    "refresh": lambda name: workspace().refresh(name),
    "cancel": lambda call_id: workspace().cancel_call(call_id),
    "stop": lambda: workspace().stop(),
    "clear": lambda: workspace().clear(),
    "setup": lambda: open_setup(state.choice.provider),
}


def pressed(label: str, key: str, what: Any = None, disabled: bool = False, type: str = "secondary") -> bool:
    """A button whose click is not lost.

    `if st.button(...)` is true in one run only. When another click or the timer stops that run before it gets here,
    nothing happens. This keeps the click until a run handles it. The note is on the workspace, because Streamlit drops
    what a stopped run writes into the session state. `what` is what the button is for. When that changed in
    the meantime, or after some seconds, the click no longer counts.
    """
    st.button(label, type=type, key=key, disabled=disabled, on_click=_press, args=(key, what))
    space = workspace()
    if space.pressed is None or space.pressed[0] != key:
        return False
    _, for_what, at = space.pressed
    space.pressed = None
    return not disabled and for_what == what and time.monotonic() - at < PRESS_COUNTS


def _press(key: str, what: Any) -> None:
    workspace().pressed = (key, what, time.monotonic())


# Commands that pages use directly -----------------------------------------------------------------------------


def ask(question: str) -> None:
    question = question.strip()
    if not question:
        return
    state.notice = None
    refused(lambda: workspace().ask(question, state.choice, state.attached))
    if state.notice:
        state.refused = question
    else:
        state.attached = None


def run_tool(server: str, tool: ToolInfo, arguments: dict[str, Any]) -> None:
    state.notice = None
    call_id = refused(lambda: workspace().run_tool(server, tool.name, arguments))
    if call_id:
        state.last[server, tool.name] = call_id


def open_dialog(way: str, server: Server | None = None, suggested: bool = False) -> None:
    """Open the add server dialog, empty or with the values of a server. A suggested server is a new one."""
    for key in [k for k in state if str(k).startswith("new-")]:
        del state[key]
    state.opened += 1
    state.adding, state.editing, state.reviewed = way, server.name if server and not suggested else None, None
    state.suggested = suggested
    if server is None:
        return
    from ..security import join_args

    state[new("name")] = server.name
    if isinstance(server, HttpServer):
        state[new("url")] = server.url
        state[new("auth")] = server.auth
        state[new("header")], state[new("client")] = server.header_name or "", server.client_id or ""
    else:
        state[new("command")], state[new("args")] = server.command, join_args(server.args)
        state[new("env")], state[new("cwd")] = " ".join(server.env_names), server.cwd or ""


def new(field: str) -> str:
    """The key of a field in the add server dialog. Each opening has its own keys.

    The browser can send the text of a field after the dialog closed. That must not appear in the next one.
    """
    return f"new-{state.opened}-{field}"


def close_dialog() -> None:
    state.opened += 1
    state.adding = state.editing = state.setup = None


def open_setup(provider: str) -> None:
    state.setup = provider if provider != "demo" else None
    state.listed = {}  # ask again for the list of models, also after an error


def choose(choice: ModelChoice) -> None:
    state.choice = replace(choice)
    state.choices[choice.provider] = choice
