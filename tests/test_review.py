"""One test for each problem that the review of version 2 confirmed."""

from __future__ import annotations

import asyncio
import gzip
import json
import sys
import threading
import time
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx2
import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage
from langchain_core.outputs import ChatGenerationChunk

from streamlit_mcp_playground import convert, forms, models, render, security, server_list, web
from streamlit_mcp_playground.pages import resources
from streamlit_mcp_playground.scripted import ScriptedModel, lines, use
from streamlit_mcp_playground.security import GuardedTransport, Refused, Rules, check_address, check_url
from streamlit_mcp_playground.types import Answer, HttpServer, ModelChoice, StdioServer
from streamlit_mcp_playground.web import SameOrigin

from .conftest import LOCAL, connect, finished, python_server, until

SERVERS = Path(__file__).parent / "servers"
ODD, RAW = str(SERVERS / "odd.py"), str(SERVERS / "raw.py")


def idle(space) -> None:
    until(lambda: not space.answering)


# Security -----------------------------------------------------------------------------------------------------


def visit(origin: str | None, kind: str = "websocket", method: str = "GET") -> list[dict]:
    """What the app answers to a page with this origin."""
    sent: list[dict] = []

    async def inner(_scope, _receive, send) -> None:
        await send(
            {"type": "websocket.accept"} if kind == "websocket" else {"type": "http.response.start", "status": 200}
        )

    async def receive() -> dict:
        return {"type": "websocket.connect"}

    async def send(message: dict) -> None:
        sent.append(message)

    headers = [(b"host", b"localhost:8501")] + ([(b"origin", origin.encode())] if origin else [])
    asyncio.run(SameOrigin(inner)({"type": kind, "method": method, "headers": headers}, receive, send))
    return sent


def test_a_page_on_another_port_cannot_control_the_app():
    assert visit("http://localhost:8501")[0]["type"] == "websocket.accept"
    for origin in ("http://localhost:3000", "http://localhost", "http://evil.example", "null"):
        assert visit(origin)[0]["type"] == "websocket.close"
        assert visit(origin, "http", "PUT")[0]["status"] == 403


def test_the_usual_port_can_be_written_or_not():
    for origin, host, good in (
        ("https://app.example", "app.example:443", True),
        ("http://app.example", "app.example:443", False),
        ("http://[::1]:8501", "[::1]:8501", True),
        ("null", "", False),
    ):
        assert web._same(origin, host) is good, (origin, host)


def test_no_other_site_can_frame_the_app_or_get_an_image_request():
    policy = dict(visit(None, "http")[0]["headers"])[b"content-security-policy"].decode()
    assert "frame-ancestors 'none'" in policy and "img-src 'self' data: blob:" in policy


def test_a_line_break_cannot_hide_a_part_of_a_command():
    shown = render.command(StdioServer("x", "/bin/sh", ("-c", "# list notes\nid > file")))
    assert "\n" not in shown and "\\nid > file" in shown


@pytest.mark.parametrize("hidden", ["\ufe0f", "\U000e0101", "\u3164", "\u115f", "\u2800", "\u00a0", "\u202e", "\u200b"])
def test_characters_without_a_shape_are_shown(hidden):
    assert hidden not in render.visible(f"a{hidden}b")
    assert render.visible("line\n\ttext é 漢 🙂") == "line\n\ttext é 漢 🙂"


@pytest.mark.parametrize("text", ["![x](u)", r"\![x](u)", r"\\![x](u)", r"\\\![x](u)"])
def test_an_image_in_an_answer_is_always_escaped(text):
    found = render.answer(text)
    slashes = len(found.partition("!")[0])
    assert slashes % 2 == 1, found


def test_a_token_does_not_stay_behind_under_an_old_name(space, http_server):
    first = http_server(ODD, "--value", "Bearer secret-token-1")
    second = http_server(ODD, "--value", "Bearer secret-token-1")
    connect(space, HttpServer("docs", first, "bearer"), "secret-token-1")
    space.add(HttpServer("other", first, "bearer"), "secret-token-1", replaces="docs")
    until(lambda: space.server("other").status == "ready")
    space.list_only(HttpServer("docs", second, "bearer"))
    with pytest.raises(Refused, match="token"):
        space.reconnect("docs")


def test_an_answer_does_not_count_for_a_server_that_was_replaced(space):
    connect(space)
    call = space.run_tool("library", "cancel_hold", {"hold_id": 1})
    question = until(space.asks)[0]
    server = StdioServer("library", sys.executable, ("-m", "streamlit_mcp_playground.example_server"))
    space.confirm(server)  # it has the same tool
    space.add(server, replaces="library")
    until(lambda: space.server("library").status == "ready")
    space.answer(Answer(question.id, "accept"))
    assert finished(space, call).status == "error"


def test_the_rule_is_about_what_the_tool_is_now(space):
    """The server says "read only" first, and "destructive" in the middle of the turn."""
    connect(space, python_server("raw", RAW, "turns-bad"))
    space.ask_with("go", ScriptedModel(script=lines(use("quick", {}), AIMessage("done")), pause=1.5))
    space.refresh("raw")
    until(lambda: space.server("raw").tools[3].destructive, 1.4)
    assert until(space.asks)[0].tool.destructive
    space.stop()


def test_a_removed_server_leaves_no_token_in_the_export(space, http_server):
    address = http_server(ODD, "--value", "Bearer secret-token-1")
    connect(space, HttpServer("docs", address, "bearer"), "secret-token-1")
    call = finished(space, space.run_tool("docs", "delete_row", {"row": 1}))
    space._calls[call.id] = replace(call, error="you sent secret-token-1")
    space.remove("docs")
    assert "secret-token-1" not in space.export()


def test_a_server_on_the_internet_cannot_name_an_address_on_this_computer(monkeypatch):
    names = {"127.0.0.1": ["127.0.0.1"], "localhost": ["127.0.0.1"], "both.example": ["93.184.215.14", "127.0.0.1"]}
    names["evil.example"] = ["93.184.215.14"]

    async def resolve(host, _port):
        return names[host]

    def send(transport, url="http://127.0.0.1:9/admin"):
        asyncio.run(transport.handle_async_request(httpx2.Request("POST", url)))

    async def no_connection(_pool, _request):
        raise httpx2.ConnectError("not in a test")

    monkeypatch.setattr(security, "resolve", resolve)
    monkeypatch.setattr(httpx2.AsyncHTTPTransport, "handle_async_request", no_connection)
    for home in ("https://evil.example/mcp", "https://both.example/mcp"):
        with pytest.raises(Refused, match="on this computer"):
            send(GuardedTransport(LOCAL, home=home))
    with pytest.raises(httpx2.ConnectError):  # a local server may: the request goes out
        send(GuardedTransport(LOCAL, home="http://localhost:9/mcp"))
    evil = GuardedTransport(LOCAL, home="https://evil.example/mcp")
    with pytest.raises(httpx2.ConnectError):
        send(evil, "https://evil.example/mcp")
    names["evil.example"] = ["127.0.0.1"]  # now the name itself points here
    for url in ("https://evil.example/mcp", "http://127.0.0.1:9/admin"):
        with pytest.raises(Refused, match="on this computer"):
            send(evil, url)


@pytest.mark.parametrize("address", ["fec0::1", "::a9fe:a9fe", "64:ff9b:1::a9fe:a9fe", "fd20:ce::254"])
def test_more_ipv6_forms_are_checked(address):
    with pytest.raises(Refused):
        check_address(address, "https", Rules())


def test_a_name_that_only_looks_like_another_is_shown_in_its_real_form():
    assert "xn--" in check_url("https://\u0430pple.com/login")
    assert "evil.example" in check_url("https://google.com\u3002evil.example/") and "\u3002" not in check_url(
        "https://google.com\u3002evil.example/"
    )
    with pytest.raises(Refused):
        check_url("https://a.com%2f.evil.com/")


class Plain(BaseHTTPRequestHandler):
    """A small MCP server that answers with plain JSON. The name of the tool says what it does wrong."""

    def log_message(self, *_):
        pass

    def do_GET(self):
        self.send_error(405)

    def do_POST(self):
        asked = json.loads(self.rfile.read(int(self.headers["content-length"])))
        if "id" not in asked:
            self.send_response(202)
            self.send_header("content-length", "0")
            return self.end_headers()
        info = {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}}}
        kinds = [{"name": n, "inputSchema": {"type": "object"}} for n in ("small", "large", "packed")]
        name = asked.get("params", {}).get("name")
        text = "x" * (3_000_000 if name == "large" else 10)
        result = {
            "initialize": {**info, "serverInfo": {"name": "plain", "version": "1"}},
            "tools/list": {"tools": kinds},
        }.get(asked["method"], {"content": [{"type": "text", "text": text}]})
        body = json.dumps({"jsonrpc": "2.0", "id": asked["id"], "result": result}).encode()
        self.send_response(200)
        if name == "packed":
            body = gzip.compress(body)
            self.send_header("content-encoding", "gzip")
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        return None


def test_an_answer_that_is_too_large_or_packed_fails_alone(space, monkeypatch):
    monkeypatch.setattr(security, "MAX_BODY", 1_000_000)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Plain)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        connect(space, HttpServer("plain", f"http://127.0.0.1:{server.server_port}/mcp"))
        for name in ("large", "packed", "small"):
            call = finished(space, space.run_tool("plain", name, {}))
            assert call.status == ("done" if name == "small" else "error"), (name, call.error)
            assert name == "small" or call.error
    finally:
        server.shutdown()
        server.server_close()


def test_ollama_does_not_get_a_key_of_the_environment(monkeypatch):
    monkeypatch.setenv("OLLAMA_API_KEY", "cloud-key-123456")
    model = models.build(ModelChoice("ollama", "x", base_url="http://127.0.0.1:9"), LOCAL)
    for client in (model._client, model._async_client):
        assert "cloud-key" not in str(client._client.headers.get("authorization"))


def test_one_example_server_for_each_visitor_of_a_shared_copy(space):
    space.rules = replace(space.rules, shared=True)
    connect(space)
    with pytest.raises(Refused):
        space.add_example()


# Schemas and forms --------------------------------------------------------------------------------------------


def test_a_schema_that_takes_forever_is_not_checked_and_blocks_nobody(space, runtime):
    connect(space, python_server("raw", RAW))
    started = time.monotonic()
    call = finished(space, space.run_tool("raw", "bomb", {}))
    assert call.status == "done" and call.schema_ok is None
    assert time.monotonic() - started < 6


def test_a_long_list_and_a_nested_reference_block_nobody(space):
    connect(space, python_server("raw", RAW, "broken-schema"))
    started = time.monotonic()
    call = finished(space, space.run_tool("raw", "long_list", {}))
    assert call.schema_ok is True
    space.ask_with("q", ScriptedModel(script=lines(AIMessage("ok"))))
    idle(space)
    turn = space.turns()[-1]
    assert turn.status == "done" and any("too large" in (s.error or "") for s in turn.steps if hasattr(s, "tool"))
    assert time.monotonic() - started < 8
    assert not convert.expands_to_more({"properties": {"a": {"$ref": "#"}}})


def test_a_flood_of_log_messages_is_not_printed(space, capfd):
    from streamlit_mcp_playground import connections

    connect(space)
    assert space._connections["library"].client._session_kwargs["logging_callback"] is not None
    asyncio.run(connections._no_log("x" * 100_000))
    assert "xxx" not in "".join(capfd.readouterr())


@pytest.mark.parametrize("value", [{"a": [1, 1]}, {"a": [{"b": 1}, {"b": 1}]}])
def test_repeated_items_are_found(value):
    schema = {"properties": {"a": {"uniqueItems": True}}}
    assert convert.schema_errors(value, schema) == ["a: The list has the same item more than once."]
    assert convert.schema_errors({"a": [1, "1", True]}, schema) == []


def test_a_removed_pattern_does_not_make_a_good_value_wrong():
    schema = {"type": "object", "patternProperties": {"^x": {}}, "additionalProperties": False}
    assert not convert.schema_errors({"x1": 1}, schema)
    assert not convert.schema_errors(
        "a", {"oneOf": [{"type": "string", "pattern": "a"}, {"type": "string", "pattern": "b"}]}
    )
    assert not convert.schema_errors("a", {"not": {"pattern": "b"}})
    named = {"patternProperties": {"^x-": {}}, "additionalProperties": False}
    assert not convert.schema_errors({"x-a": 1}, {"anyOf": [named, {"type": "null"}]})
    assert convert.schema_errors({"pattern": "a"}, {"const": {"pattern": "a"}}) == []
    assert convert.schema_errors({"pattern": "b"}, {"const": {"pattern": "a"}})
    both = {"type": "object", "required": ["n"], "properties": {"s": {"type": "string", "pattern": "a"}}}
    assert convert.schema_errors({"s": "b"}, both)  # other rules still count


@pytest.mark.parametrize(
    "field",
    [
        {"type": {"a": 1}},
        {"type": "integer", "minimum": 5, "maximum": 1},
        {"type": "integer", "minimum": 10**400},
        {"type": "number", "maximum": 10**400},
        {"type": ["string", {"a": 1}]},
        {"$ref": "#/nope"},
        True,
    ],
)
def test_a_broken_schema_still_gives_a_field(field):
    found = forms.fields({"type": "object", "properties": {"n": field}})
    assert [f.name for f in found] == ["n"]
    if field == {"type": "integer", "minimum": 5, "maximum": 1}:
        assert (found[0].minimum, found[0].maximum) == (None, None)


def test_an_empty_text_can_be_a_choice_and_an_empty_list_an_answer():
    schema = {
        "required": ["a", "b"],
        "properties": {"a": {"enum": ["", "x"]}, "b": {"type": "array", "items": {"enum": ["y"]}}},
    }
    assert forms.arguments(forms.fields(schema), {"a": "", "b": []}) == ({"a": "", "b": []}, [])
    assert forms.arguments(forms.fields(schema), {"a": None, "b": []})[1] == ["a is required."]


@pytest.mark.parametrize("args", [('{"a":1}', "b c"), ('a"b', "it's"), ("", 'x "y" z', "C:\\a b\\")])
def test_windows_arguments_survive_an_edit(args):
    assert security.split_args(security.join_args(args, windows=True), windows=True) == args


def test_small_inputs():
    assert models.ollama_url(ModelChoice("ollama"), LOCAL, {"OLLAMA_HOST": "127.0.0.1"}) == "http://127.0.0.1:11434"
    assert models.ollama_url(ModelChoice("ollama"), LOCAL, {"OLLAMA_HOST": "box:99"}) == "http://box:99"
    many = {f"s{n}": {"command": "x"} for n in range(60)}
    assert "Only the first" in server_list.load(json.dumps({"mcpServers": many}))[1][0]
    assert "list" in server_list.load('{"mcpServers": {"a": {"command": "x", "args": "-y foo"}}}')[1][0]
    assert resources.needed("books/{id}{?page}") == ["id"]
    assert resources.expand("a/{v:3}{?q,r}", {"v": "abcdef", "q": "1 2"}) == "a/abc?q=1%202"


# Life of a call -----------------------------------------------------------------------------------------------


def test_a_disconnect_during_an_approval_ends_the_call(space):
    connect(space)
    space.ask_with("go", ScriptedModel(script=lines(use("renew_loan", {"loan_id": 881, "weeks": 3}), AIMessage("ok"))))
    question = until(space.asks)[0]
    space.disconnect("library")
    space.answer(Answer(question.id, "accept"))
    idle(space)
    assert space.turns()[-1].status == "done"
    assert [s.status for s in space.turns()[-1].steps if hasattr(s, "tool")] == ["error"]
    assert not space.busy


def test_a_question_of_a_legacy_server_closes_with_its_call(space):
    connect(space, python_server("raw", RAW))
    call = space.run_tool("raw", "ask", {})
    until(space.asks)
    space.cancel_call(call)
    finished(space, call)
    until(lambda: not space.asks(), 5)
    assert not space.busy


class BadCall(ScriptedModel):
    async def _astream(self, messages, stop=None, run_manager=None, **_):
        broken = {"name": "f", "args": "row=1", "id": "bad", "index": 0, "type": "tool_call_chunk"}
        yield ChatGenerationChunk(message=AIMessageChunk(content="", tool_call_chunks=[broken]))


def test_a_broken_tool_call_does_not_repeat_the_history(space):
    connect(space)

    def turn(model):
        space.ask_with("q", model)
        idle(space)
        return space.turns()[-1]

    turn(ScriptedModel(script=lines(AIMessage("OLD"))))
    assert turn(BadCall(script=lines())).status == "failed"
    after = lambda messages, _tools: (  # noqa: E731
        AIMessage("NEW") if isinstance(messages[-1], ToolMessage) else use("search_books", {"query": "x"}, "z")
    )
    assert turn(ScriptedModel(script=after)).texts == ("NEW",)
    assert len(space._history) == 2 + 3 + 4
    asked = {
        c["id"] for m in space._history if isinstance(m, AIMessage) for c in [*m.tool_calls, *m.invalid_tool_calls]
    }
    assert asked == {m.tool_call_id for m in space._history if isinstance(m, ToolMessage)}


def test_a_tool_call_without_an_id_does_not_hang_the_chat(space):
    class NoId(ScriptedModel):
        async def _astream(self, messages, stop=None, run_manager=None, **_):
            if isinstance(messages[-1], ToolMessage):
                yield ChatGenerationChunk(message=AIMessageChunk(content="done"))
                return
            part = {"name": "search_books", "args": self.said, "id": None, "index": 0, "type": "tool_call_chunk"}
            yield ChatGenerationChunk(message=AIMessageChunk(content="", tool_call_chunks=[part]))

        said: str = "row=1"

    connect(space)
    space.ask_with("q", NoId(script=lines()))
    idle(space)
    assert space.turns()[-1].status == "failed"
    space._history.clear()
    space.ask_with("q", NoId(script=lines(), said='{"query": "x"}'))
    idle(space)
    assert space.turns()[-1].status == "done" and space.turns()[-1].texts == ("done",)


def test_a_turn_ends_whatever_happens(space, monkeypatch):
    def fail(*_):
        raise RuntimeError("no")

    connect(space)
    monkeypatch.setattr("streamlit_mcp_playground.workspaces.closed_history", fail)
    space.ask_with("q", ScriptedModel(script=lines(AIMessage("ok"))))
    idle(space)
    assert space.turns()[-1].status == "failed"


def test_the_model_gets_a_result_that_has_only_structured_content(space):
    connect(space, python_server("raw", RAW))
    space.ask_with("q", ScriptedModel(script=lines(use("only_structured", {}), AIMessage("ok"))))
    idle(space)
    result = next(m for m in space._history if isinstance(m, ToolMessage))
    assert "42" in result.text


def test_a_failed_refresh_keeps_the_connection(space):
    connect(space, python_server("raw", RAW, "list-breaks"))
    space.refresh("raw")
    view = until(lambda: (v := space.server("raw")).error and v)
    assert view.status == "ready" and view.tools and "busy" in view.error
    assert finished(space, space.run_tool("raw", "quick", {})).status == "done"


def test_a_failed_refresh_keeps_the_resources(space):
    connect(space, python_server("raw", RAW, "resources-break"))
    assert space.server("raw").resources
    space.refresh("raw")
    view = until(lambda: (v := space.server("raw")).error and v)
    assert view.resources and "busy" in view.error


def test_a_server_that_always_announces_a_change_is_not_read_all_the_time(space):
    connect(space, python_server("raw", RAW, "always-changes"))
    before = space.version
    time.sleep(2.5)
    assert space.version - before < 6


def test_the_last_progress_report_is_shown(space):
    connect(space, python_server("raw", RAW))
    call = space.run_tool("raw", "two_reports", {})
    until(lambda: "second" in (space.call(call).progress or ""), 5)
    space.cancel_call(call)


def test_a_tool_with_a_broken_schema_does_not_stop_the_chat(space):
    connect(space, python_server("raw", RAW, "broken-schema"))
    seen = []
    space.ask_with("q", ScriptedModel(script=lambda _m, tools: (seen.extend(tools), AIMessage("ok"))[1]))
    idle(space)
    turn = space.turns()[-1]
    assert turn.status == "done" and "quick" in seen and "broken" not in seen
    assert "does not get this tool" in turn.steps[0].error


def test_many_progress_reports_do_not_fill_the_memory(space):
    connect(space, python_server("raw", RAW))
    space.policy = "never"
    space.ask_with("q", ScriptedModel(script=lines(use("many", {}), AIMessage("ok"))))
    idle(space)
    assert len(space._runs[-1].events) < 300


def test_ids_are_not_used_again_by_a_new_session(runtime):
    assert runtime.workspace("a")._id("m") != runtime.workspace("b")._id("m")


def test_a_session_that_closes_during_a_start_leaves_no_process(space, runtime):
    connect(space)

    async def both() -> None:
        server = space._connections["library"].view.server
        starting = asyncio.create_task(space._start(server, None, example=True, replaces="library"))
        await asyncio.sleep(0)
        await space.close()
        await starting
        assert not [c for c in space._connections.values() if not c._task.done()]

    runtime.loop.call(both(), timeout=20)


def test_finished_reads_are_not_kept_as_tasks(space):
    connect(space)
    fetch = space.read("library", "library://rules")
    until(lambda: space.fetched(fetch).status == "done")
    until(lambda: not space._call_tasks, 5)
