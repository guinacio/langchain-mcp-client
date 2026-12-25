"""The connection layer against real servers, over stdio and HTTP."""

import asyncio
import os
import sys
import time
from pathlib import Path

import httpx2
import pytest

from streamlit_mcp_playground.security import Refused, Rules
from streamlit_mcp_playground.types import Answer, HttpServer, StdioServer
from streamlit_mcp_playground.workspaces import Runtime

from .conftest import LOCAL, connect, finished, python_server, until

SERVERS = Path(__file__).parent / "servers"
ODD = python_server("odd", str(SERVERS / "odd.py"))
EXAMPLE = ("-m", "streamlit_mcp_playground.example_server", "--http")


def run(space, server, tool, **arguments):
    return finished(space, space.run_tool(server, tool, arguments))


def answer(space, action, content=None):
    ask = until(space.asks)[0]
    assert space.answer(Answer(ask.id, action, content))
    return ask


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


# The example server


@pytest.fixture(params=["stdio", "http"])
def library(request, space, http_server):
    if request.param == "stdio":
        return space, connect(space)
    return space, connect(space, HttpServer("library", http_server(*EXAMPLE)))


def test_the_example_over_stdio_and_http(library):
    space, name = library
    view = space.server(name)
    assert [t.name for t in view.tools][:2] == ["search_books", "list_loans"]
    assert (len(view.tools), len(view.resources), len(view.prompts)) == (
        6,
        6,
        2,
    )  # the files of the skill are resources too

    call = run(space, name, "search_books", query="cities", limit=2)
    assert (call.status, call.schema_ok, call.caller) == ("done", True, "person")
    assert call.structured["books"][0]["title"] == "Invisible Cities"

    assert run(space, name, "cover_image", isbn="9780345459404").content[0].data.startswith(b"\x89PNG")
    failed = run(space, name, "renew_loan", loan_id=884, weeks=1)
    assert failed.status == "error"
    assert "waiting for this book" in failed.error

    read = space.read(name, "library://rules")
    assert "3 weeks" in until(lambda: (f := space.fetched(read)).status == "done" and f).content[0].text
    prompt = space.fill_prompt(name, "overdue_letter", {"loan_id": "881"})
    messages = until(lambda: (f := space.fetched(prompt)).status == "done" and f).messages
    assert messages[0][0] == "user"
    assert "loan 881" in messages[0][1].text


@pytest.mark.parametrize(("action", "status"), [("accept", "done"), ("decline", "error"), ("cancel", "error")])
def test_a_server_can_ask_the_person(library, action, status):
    space, name = library
    call_id = space.run_tool(name, "renew_loan", {"loan_id": 881})
    time.sleep(0.3)
    ask = answer(space, action, {"weeks": 2} if action == "accept" else None)
    assert (ask.kind, ask.server, ask.call_id) == ("form", name, call_id)
    assert ask.schema["properties"]["weeks"]["maximum"] == 4
    call = finished(space, call_id)
    assert call.status == status
    assert call.duration_ms < 300  # the time the person needed does not count


def test_destructive_calls_ask_even_the_person(space):
    name = connect(space)
    call_id = space.run_tool(name, "cancel_hold", {"hold_id": 51})
    assert answer(space, "decline").kind == "approval"
    assert finished(space, call_id).status == "declined"
    call_id = space.run_tool(name, "cancel_hold", {"hold_id": 51})
    answer(space, "accept")
    assert "is cancelled" in finished(space, call_id).content[0].text  # it was still there


def test_cancel_and_go_on_in_the_same_process(space):
    name = connect(space, ODD)
    pid = run(space, name, "environment").structured["pid"]
    library = connect(space)
    slow = space.run_tool(library, "yearly_report", {"year": 2025, "seconds": 60})
    until(lambda: space.call(slow).progress)
    space.cancel_call(slow)
    assert finished(space, slow).status == "cancelled"
    assert run(space, library, "search_books", query="gene").status == "done"
    assert run(space, name, "environment").structured["pid"] == pid


def test_time_limit_pauses_for_the_person(space):
    """The clock of the app stops while a question is open."""
    from streamlit_mcp_playground.clock import Clock

    async def go():
        clock = Clock()

        async def work():
            with clock.paused():
                await asyncio.sleep(0.4)
            return "done"

        assert await clock.run(work(), 0.2) == "done"
        assert clock.seconds < 0.1
        with pytest.raises(TimeoutError):
            await Clock().run(asyncio.sleep(5), 0.1)

    asyncio.run(go())


# Unusual servers


def test_only_named_variables_reach_the_server(space, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-not-for-servers")
    monkeypatch.setenv("NOTES_TOKEN", "1")
    server = StdioServer("odd", ODD.command, ODD.args, ("NOTES_TOKEN",))
    names = run(space, connect(space, server), "environment").structured["names"]
    assert "NOTES_TOKEN" in names
    assert "OPENAI_API_KEY" not in names


def test_a_result_that_breaks_its_schema_is_shown_and_marked(space):
    call = run(space, connect(space, ODD), "wrong_output")
    assert (call.status, call.schema_ok, call.structured) == ("done", False, {"n": "not a number"})
    assert "is not of type 'integer'" in call.schema_error


def test_all_kinds_of_content(space):
    call = run(space, connect(space, ODD), "many_kinds")
    assert [b.kind for b in call.content] == ["text", "audio", "link", "file"]
    assert call.content[3].data == b"\x00\x01\x02"


def test_a_page_to_visit_is_shown_not_opened(space):
    name = connect(space, ODD)
    call_id = space.run_tool(name, "ask_visit", {})
    ask = answer(space, "accept")
    assert (ask.kind, ask.url) == ("url", "https://pay.example.com/bill?id=1")
    assert finished(space, call_id).content[0].text == "accept"
    assert finished(space, space.run_tool(name, "ask_visit", {"url": "javascript:alert(1)"})).status == "error"


def test_a_server_that_crashes(space):
    name = connect(space, ODD)
    assert run(space, name, "crash").status == "error"
    view = until(lambda: (v := space.server(name)).status == "failed" and v)
    assert "about to crash" in view.log
    space.reconnect(name)
    until(lambda: space.server(name).status == "ready")


@pytest.mark.parametrize(
    ("server", "text"),
    [
        (StdioServer("a", "no-such-command-here"), "was not found"),
        (python_server("a", "-c", "import sys; sys.exit('bad config')"), "closed"),
        (HttpServer("a", "http://127.0.0.1:9/mcp"), "could not be reached"),
        (HttpServer("a", "http://169.254.169.254/mcp"), "never allowed"),
    ],
)
def test_failures_are_explained(space, server, text):
    if isinstance(server, StdioServer):
        space.confirm(server)
    space.add(server)
    view = until(lambda: (v := space.server("a")).status == "failed" and v)
    assert text in view.error
    assert "bad config" in view.log or "-c" not in getattr(server, "args", ())


# Tokens and sign-in


@pytest.mark.parametrize(
    ("auth", "header", "value"),
    [("bearer", None, "Bearer tok-12345"), ("header", "X-Key", "tok-12345")],
)
def test_tokens(space, http_server, auth, header, value):
    url = http_server(str(SERVERS / "odd.py"), "--header", header or "authorization", "--value", value)
    space.add(HttpServer("closed", url))
    assert "sign-in" in until(lambda: (v := space.server("closed")).status == "needs_sign_in" and v).error
    name = connect(space, HttpServer("open", url, auth, header), "tok-12345")
    assert run(space, name, "delete_row", row=1).status == "done"
    assert "tok-12345" not in space.export()
    space.disconnect(name)
    space.reconnect(name)  # the token is still there for this session
    until(lambda: space.server(name).status == "ready")


def test_oauth_from_start_to_end(space, http_server):
    url = http_server(str(SERVERS / "signin.py"))
    space.add(HttpServer("private", url, "oauth"))
    ask = until(space.asks)[0]
    assert (ask.kind, space.server("private").status) == ("sign_in", "needs_sign_in")
    assert ask.url.startswith(url.removesuffix("/mcp") + "/authorize?")
    assert "code_challenge=" in ask.url
    page = httpx2.get(ask.url, follow_redirects=True)  # what the browser of the person does
    assert page.status_code == 200
    until(lambda: space.server("private").status == "ready")
    assert not space.asks()
    assert run(space, "private", "secret_word").content[0].text == "xyzzy"


def test_oauth_can_be_cancelled(space, http_server):
    space.add(HttpServer("private", http_server(str(SERVERS / "signin.py")), "oauth"))
    answer(space, "cancel")
    assert "cancelled" in until(lambda: (v := space.server("private")).status == "failed" and v).error


def test_no_oauth_on_a_shared_copy():
    runtime = Runtime(Rules(shared=True))
    try:
        with pytest.raises(Refused, match="your own computer"):
            runtime.workspace("a").add(HttpServer("a", "https://a.example/mcp", "oauth"))
    finally:
        runtime.close()


# Sessions


def test_two_sessions_do_not_share_a_connection(runtime):
    """v1 problem 8: a second browser closed the connection of the first."""
    one, two = runtime.workspace("one"), runtime.workspace("two")
    first, second = connect(one, ODD), connect(two, ODD)
    pids = {run(one, first, "environment").structured["pid"], run(two, second, "environment").structured["pid"]}
    assert len(pids) == 2
    two.remove(second)
    assert run(one, first, "environment").status == "done"
    assert two.servers() == []


@pytest.mark.skipif(sys.platform == "win32", reason="os.kill has another meaning there")
def test_an_abandoned_session_ends_its_processes():
    runtime = Runtime(LOCAL, lease=0.3, sweep=0.1)
    try:
        space = runtime.workspace("a")
        pid = None

        def ready():
            runtime.workspace("a")
            return space.server("odd") and space.server("odd").status == "ready"

        space.confirm(ODD)
        space.add(ODD)
        until(ready)
        call = space.run_tool("odd", "environment", {})
        pid = finished(space, call).structured["pid"]
        assert alive(pid)
        until(lambda: runtime.count() == 0)
        until(lambda: not alive(pid))
        assert runtime.workspace("a") is not space
        # Closed while it is still connecting
        late = runtime.workspace("b")
        late.confirm(ODD)
        late.add(ODD)
        until(lambda: runtime.count() == 0)
        assert late.closed
    finally:
        runtime.close()


def test_a_command_is_checked_by_the_workspace_itself(space):
    with pytest.raises(Refused, match="not been confirmed"):
        space.add(ODD)
    space.list_only(ODD)
    with pytest.raises(Refused, match="not been confirmed"):
        space.reconnect("odd")
    assert space.server("odd").status == "closed"


def test_the_example_starts_where_commands_are_off():
    runtime = Runtime(Rules(shared=True))
    try:
        space = runtime.workspace("a")
        connect(space)
        with pytest.raises(Refused, match="Commands are off"):
            space.confirm(ODD)
            space.add(ODD)
    finally:
        runtime.close()


def test_names_are_unique(space):
    assert (connect(space), connect(space)) == ("library", "library-2")
    space.confirm(ODD)
    with pytest.raises(Refused, match="already"):
        space.add(StdioServer("library", ODD.command, ODD.args))
