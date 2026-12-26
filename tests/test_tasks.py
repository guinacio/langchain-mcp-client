"""Tools that a server runs as tasks: the usual ways to end, Stop at any moment, and servers that misbehave."""

import asyncio
import contextlib
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx2
import pytest
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from langchain_core.messages import AIMessage
from mcp import MCPError

from streamlit_mcp_playground import tasks
from streamlit_mcp_playground.calls import Running
from streamlit_mcp_playground.scripted import ScriptedModel, lines, use
from streamlit_mcp_playground.security import Refused
from streamlit_mcp_playground.types import Answer, HttpServer, ToolCall
from streamlit_mcp_playground.workspaces import Runtime

from .conftest import LOCAL, connect, finished, python_server, until

SERVER = str(Path(__file__).parent / "servers" / "tasks.py")
ODD = python_server("odd", SERVER)
EXAMPLE = ("-m", "streamlit_mcp_playground.example_server", "--http")


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    """The test server asks for a look each 50 ms. The app would wait longer."""
    monkeypatch.setattr(tasks, "MIN_PAUSE", 0.05)
    monkeypatch.setattr(tasks, "OUTAGE", 0.2)


def run(space, server, tool, **arguments) -> ToolCall:
    return finished(space, space.run_tool(server, tool, arguments))


def seen(space, server, method="") -> list[dict]:
    """What the server got about tasks."""
    return [s for s in run(space, server, "seen").structured["seen"] if s["method"].startswith(method)]


def settled(space, call_id) -> ToolCall:
    """The call after Stop, when the app no longer waits for the server."""
    finished(space, call_id)
    until(lambda: not space.busy)
    return space.call(call_id)


def reply(space, action="accept", content=None, number=0):
    ask = until(lambda: len(space.asks()) > number and space.asks())[number]
    assert space.answer(Answer(ask.id, action, content))
    return ask


# The example server


@pytest.fixture(params=["stdio", "http"])
def library(request, space, http_server):
    if request.param == "stdio":
        return space, connect(space)
    return space, connect(space, HttpServer("library", http_server(*EXAMPLE)))


def test_the_example_runs_a_task_asks_and_ends(library):
    space, name = library
    assert space.server(name).has_tasks
    call_id = space.run_tool(name, "check_shelves", {"seconds": 5})
    until(lambda: "Shelf" in (space.call(call_id).progress or ""))
    assert space.call(call_id).status == "running"
    ask = reply(space, content={"move": True})
    assert (ask.kind, ask.server, ask.call_id) == ("form", name, call_id)
    call = finished(space, call_id)
    assert (call.status, call.schema_ok, call.task.status) == ("done", True, "completed")
    assert call.structured == {"shelves": 4, "books": 5, "moved": ["In Patagonia"]}
    assert call.progress is None
    methods = [s.method for s in call.task.steps]
    assert methods[0] == "tools/call"
    assert "tasks/update" in methods


def test_stop_ends_the_task_of_the_example(library):
    space, name = library
    call_id = space.run_tool(name, "check_shelves", {"seconds": 60})
    until(lambda: space.call(call_id).task)
    space.cancel_call(call_id)
    call = settled(space, call_id)
    assert (call.status, call.task.status, call.task.note) == ("cancelled", "cancelled", tasks.STOPPED)


def test_a_tool_that_is_no_task_stays_as_it_was(space):
    call = run(space, connect(space), "yearly_report", year=2025, seconds=0)
    assert (call.status, call.task) == ("done", None)


# The ways a task ends


def test_a_task_that_ends(space):
    name = connect(space, ODD)
    call = run(space, name, "ends")
    assert (call.status, call.content[0].text) == ("done", "the result")
    assert call.task.id == "ends-1"
    assert [s.answer for s in call.task.steps] == ["working", "working: look 1", "working: look 2", "completed"]
    assert not seen(space, name, "tasks/cancel")


@pytest.mark.parametrize(
    ("tool", "text"),
    [
        ("tool_error", "no such shelf"),
        ("fails", "The task failed. it broke\\u202e"),
        ("fails_oddly", "The task failed. out of paper"),
        ("server_cancels", "The server stopped the task. closing time"),
        ("no_result", "The task ended without a result."),
        ("bad_result", "The task ended with something that is not the result of a tool."),
        ("task_in_task", "The task ended without a result."),
    ],
)
def test_a_task_that_ends_badly_says_why(space, tool, text):
    name = connect(space, ODD)
    call = run(space, name, tool)
    assert (call.status, call.error) == ("error", text)
    assert not space.busy
    assert not seen(space, name, "tasks/cancel")  # there is nothing to stop


def test_a_task_that_has_ended_before_the_first_look(space):
    call = run(space, connect(space, ODD), "ended_at_once")
    assert (call.status, call.content[0].text) == ("done", "the result")


# Questions


@pytest.mark.parametrize("action", ["accept", "decline", "cancel"])
def test_an_answer_goes_to_the_task(space, action):
    name = connect(space, ODD)
    call_id = space.run_tool(name, "asks", {})
    reply(space, action, {"name": "Ada"} if action == "accept" else None)
    call = finished(space, call_id)
    wanted = {"a": {"action": action} | ({"content": {"name": "Ada"}} if action == "accept" else {})}
    assert json.loads(call.content[0].text) == wanted
    assert len(seen(space, name, "tasks/update")) == 1


def test_two_questions_are_answered_together(space):
    name = connect(space, ODD)
    call_id = space.run_tool(name, "asks_two", {})
    until(lambda: len(space.asks()) == 2)
    assert {a.message for a in space.asks()} == {"First?", "Second?"}
    reply(space, content={"name": "one"})
    time.sleep(0.2)
    assert space.call(call_id).status == "running"
    assert not seen(space, name, "tasks/update")
    reply(space, content={"name": "two"})
    assert set(json.loads(finished(space, call_id).content[0].text)) == {"a", "b"}
    assert len(seen(space, name, "tasks/update")) == 1


def test_a_question_that_is_still_listed_is_not_asked_again(space):
    name = connect(space, ODD)
    call_id = space.run_tool(name, "slow_ack", {})
    ask = reply(space, content={"name": "Ada"})
    until(lambda: not space.asks())
    while space.call(call_id).status == "running":
        assert all(a.id == ask.id for a in space.asks())
        time.sleep(0.01)
    assert space.call(call_id).status == "done"
    assert len(seen(space, name, "tasks/update")) == 1


def test_a_question_closes_when_the_server_takes_it_back(space):
    name = connect(space, ODD)
    call_id = space.run_tool(name, "takes_back", {})
    until(space.asks)
    assert finished(space, call_id).status == "done"
    assert not space.asks()
    assert not seen(space, name, "tasks/update")


def test_the_page_is_quiet_while_a_person_types_an_answer(space):
    call_id = space.run_tool(connect(space, ODD), "asks", {})
    until(space.asks)
    time.sleep(0.2)
    before = space.version
    time.sleep(0.5)  # about ten looks
    assert space.version == before
    space.cancel_call(call_id)


def test_the_limit_waits_for_the_person(space, monkeypatch):
    monkeypatch.setattr(tasks, "TASK_LIMIT", 0.5)
    call_id = space.run_tool(connect(space, ODD), "asks", {})
    until(space.asks)
    time.sleep(0.8)
    reply(space, content={"name": "Ada"})
    assert finished(space, call_id).status == "done"


@pytest.mark.parametrize(
    ("tool", "text"),
    [
        ("wants_a_model", "The task needs something that this app cannot give."),
        ("opens_a_file", "The question of the task could not be shown."),
        ("new_question_each_time", "The task asked more than 20 questions."),
    ],
)
def test_a_question_that_cannot_be_asked_ends_the_call_and_the_task(space, tool, text):
    name = connect(space, ODD)
    call_id = space.run_tool(name, tool, {})
    call = settled(space, call_id)
    assert call.status == "error"
    assert call.error.startswith(text)
    assert not space.asks()
    assert len(seen(space, name, "tasks/cancel")) == 1
    assert call.task.note == tasks.STOPPED


def test_a_question_before_the_task_and_then_the_task(space):
    name = connect(space, ODD)
    call_id = space.run_tool(name, "asks_before_task", {})
    reply(space, content={"name": "Ada"})
    until(lambda: space.call(call_id).task)
    space.cancel_call(call_id)
    assert settled(space, call_id).task.note == tasks.STOPPED


# Stop


def test_stop_while_a_question_is_open(space):
    name = connect(space, ODD)
    call_id = space.run_tool(name, "asks", {})
    ask = until(space.asks)[0]
    space.cancel_call(call_id)
    call = settled(space, call_id)
    assert (call.status, call.task.note) == ("cancelled", tasks.STOPPED)
    assert not space.asks()
    assert not space.answer(Answer(ask.id, "accept", {"name": "late"}))
    assert not seen(space, name, "tasks/update")
    assert len(seen(space, name, "tasks/cancel")) == 1


def test_stop_before_the_id_of_the_task_is_known(space):
    name = connect(space, ODD)
    call_id = space.run_tool(name, "late", {})
    time.sleep(0.2)
    space.cancel_call(call_id)
    until(lambda: space.call(call_id).status == "cancelled", 0.3)  # at once for the person
    assert space.busy  # the page has to look again
    call = settled(space, call_id)
    assert (call.status, call.task.id, call.task.note) == ("cancelled", "late-1", tasks.STOPPED)
    assert [s["method"] for s in seen(space, name)] == ["tasks/cancel", "tasks/get"]


def test_stop_of_a_tool_that_is_no_task_cancels_the_request(space, monkeypatch):
    monkeypatch.setattr(tasks, "CREATED_WITHIN", 0.3)
    name = connect(space, ODD)
    call_id = space.run_tool(name, "slow_and_plain", {})
    space.cancel_call(call_id)
    call = settled(space, call_id)
    assert (call.status, call.task) == ("cancelled", None)
    assert len(until(lambda: seen(space, name, "notifications/cancelled"))) == 1


def test_stop_during_a_question_before_the_task_sends_no_answer(space):
    name = connect(space, ODD)
    call_id = space.run_tool(name, "asks_before", {})
    until(space.asks)
    space.cancel_call(call_id)
    assert settled(space, call_id).status == "cancelled"
    assert not space.asks()
    assert not seen(space, name, "tools/call")  # the call did not go out again with an answer


def test_a_server_that_does_not_stop(space, monkeypatch):
    monkeypatch.setattr(tasks, "STOP_LIMIT", 0.5)
    call_id = space.run_tool(connect(space, ODD), "stubborn", {})
    until(lambda: space.call(call_id).task)
    space.cancel_call(call_id)
    call = settled(space, call_id)
    assert (call.status, call.task.status, call.task.note) == ("cancelled", "working", tasks.NOT_SURE)


def test_a_task_that_ends_before_the_stop(space):
    call_id = space.run_tool(connect(space, ODD), "quits_late", {})
    until(lambda: space.call(call_id).task)
    space.cancel_call(call_id)
    call = settled(space, call_id)
    assert (call.status, call.content, call.task.note) == ("cancelled", (), tasks.TOO_LATE)


def test_two_calls_at_once_do_not_mix(space):
    name = connect(space, ODD)
    first, second, third = (space.run_tool(name, tool, {}) for tool in ("never", "asks", "ends"))
    until(lambda: space.asks() and space.call(first).task)
    space.cancel_call(first)
    assert finished(space, third).status == "done"
    assert settled_note(space, first) == tasks.STOPPED
    assert until(space.asks)[0].call_id == second
    reply(space, content={"name": "Ada"})
    assert "Ada" in finished(space, second).content[0].text
    assert [s["taskId"] for s in seen(space, name, "tasks/cancel")] == [space.call(first).task.id]


def settled_note(space, call_id) -> str:
    return until(lambda: (n := space.call(call_id).task.note) and n != tasks.STOPPING and n)


def test_stop_of_an_ordinary_tool_keeps_it_from_finishing(space):
    """Review 1: for 5 seconds after its start, Stop did not reach a tool that is no task."""
    name = connect(space, ODD)
    call_id = space.run_tool(name, "writes", {})
    time.sleep(0.3)
    space.cancel_call(call_id)
    assert settled(space, call_id).error is None
    time.sleep(2)
    assert not seen(space, name, "finished")


def test_stop_says_when_the_tool_had_already_finished(space):
    call_id = space.run_tool(connect(space, ODD), "quick_and_plain", {})
    time.sleep(0.1)
    space.cancel_call(call_id)
    call = settled(space, call_id)
    assert (call.status, call.error) == ("cancelled", "The tool had already finished on the server.")


def test_the_last_look_after_a_stop_is_at_the_limit(space, monkeypatch):
    """Review 5: with a long poll interval the app looked once and gave up."""
    monkeypatch.setattr(tasks, "STOP_LIMIT", 0.4)
    call_id = space.run_tool(connect(space, ODD), "slow_to_stop", {})
    until(lambda: (t := space.call(call_id).task) and len(t.steps) > 1)
    space.cancel_call(call_id)
    assert settled(space, call_id).task.note == tasks.STOPPED


def test_many_stops_leave_nothing_behind(space):
    """Review 7: a second Stop at the wrong moment left an entry, and each later disconnect waited for it."""
    name = connect(space, ODD)
    for number in range(12):
        call_id = space.run_tool(name, "never", {})
        until(lambda call_id=call_id: space.call(call_id).task)
        task = space._call_tasks[call_id]
        space._loop.call(_cancel_twice(task, number % 4))
        settled(space, call_id)
    assert not space._connections[name]._following


async def _cancel_twice(task, steps):
    task.cancel()
    for _ in range(steps):
        await asyncio.sleep(0)
    task.cancel()


# The end of the connection and of the session


@pytest.mark.parametrize("way", ["disconnect", "stop first"])
def test_disconnect_before_the_id_is_known_stops_the_task(space, way):
    """Review 2: the task went on. Over stdio the end of the process hides this, so the log must show the cancel."""
    name = connect(space, ODD)
    call_id = space.run_tool(name, "late", {})
    time.sleep(0.2)
    if way == "stop first":
        space.cancel_call(call_id)
    space.disconnect(name)
    call = settled(space, call_id)
    assert (call.status, call.task.note) == ("cancelled" if way == "stop first" else "error", tasks.STOPPED)


@pytest.mark.parametrize("tool", ["never", "asks", "silent"])
def test_disconnect_stops_the_task_first(space, tool):
    name = connect(space, ODD)
    call_id = space.run_tool(name, tool, {})
    until(lambda: space.asks() if tool == "asks" else space.call(call_id).task)
    space.disconnect(name)
    call = finished(space, call_id)
    assert (call.status, call.error) == ("error", "The connection ended before the call did.")
    assert "tasks/cancel" in space.server(name).log or call.task.note == tasks.STOPPED
    until(lambda: space.call(call_id).task.note != tasks.STOPPING)
    assert not space.busy


def test_the_end_of_a_session_stops_its_tasks():
    """A reload of the page starts a new session. The old one closes a little later."""
    runtime = Runtime(LOCAL)
    try:
        space = runtime.workspace("old")
        name = connect(space, ODD)
        call_id = space.run_tool(name, "never", {})
        until(lambda: space.call(call_id).task)
        started = time.monotonic()
        runtime.loop.call(space.close(), timeout=20)
        assert time.monotonic() - started < 6
        assert settled_note(space, call_id) == tasks.STOPPED
    finally:
        runtime.close()


def test_a_server_that_dies_during_a_task(space):
    name = connect(space, ODD)
    call_id = space.run_tool(name, "never", {})
    until(lambda: space.call(call_id).task)
    space.run_tool(name, "dies", {})
    call = settled(space, call_id)
    assert (call.status, call.task.note) == ("error", tasks.NOT_SURE)
    until(lambda: space.server(name).status == "failed")


# Servers that misbehave


@pytest.mark.parametrize(
    ("tool", "text"),
    [
        ("other_id", "The server answered with the state of another task."),
        ("odd_status", "The server sent a task state that does not exist."),
        ("no_id", "The server sent a task without a usable ID."),
        ("long_id", "The server sent a task without a usable ID."),
        ("forgotten", "no such task"),
        ("broken", "busy"),
    ],
)
def test_wrong_answers_about_a_task(space, tool, text):
    call = run(space, connect(space, ODD), tool)
    assert (call.status, call.error) == ("error", text)
    assert not call.content


def test_a_few_failed_looks_do_not_end_the_call(space):
    assert run(space, connect(space, ODD), "hiccup").status == "done"


def test_an_outage_does_not_end_a_task(space, monkeypatch):
    """Review 4: three failed looks in a row ended the call, also when they were close together."""
    monkeypatch.setattr(tasks, "OUTAGE", 30)
    monkeypatch.setattr(tasks, "REQUEST_LIMIT", 0.1)
    monkeypatch.setattr(tasks, "MAX_PAUSE", 0.1)
    name = connect(space, ODD)
    assert run(space, name, "outage").status == "done"
    assert not seen(space, name, "tasks/cancel")


@pytest.mark.parametrize(
    ("tool", "text"),
    [
        ("says_the_id", "The task failed. Task (ID) broke"),
        ("forgets_and_says_the_id", "Task (ID) not found\\u202e"),
    ],
)
def test_the_id_in_a_text_of_the_server_is_hidden(space, tool, text):
    """Review 3: an error text took the ID to the model and into the export."""
    call = run(space, connect(space, ODD), tool)
    assert call.error == text
    assert call.task.id not in space.export()


def test_an_unknown_task_is_not_stopped(space):
    """Review 6."""
    name = connect(space, ODD)
    assert run(space, name, "forgotten").task.note == ""
    assert not space.busy
    assert not seen(space, name, "tasks/cancel")


def test_only_a_state_counts_as_an_answer_about_a_task(space):
    """Review 9."""
    call = run(space, connect(space, ODD), "created_again")
    assert (call.status, call.error) == ("error", "The server sent an answer that does not fit to tasks/get.")


def test_a_flood_of_questions_ends_the_task_at_the_first_look(space):
    """Review 10."""
    name = connect(space, ODD)
    call_id = space.run_tool(name, "many_questions", {})
    assert settled(space, call_id).error == "The task asked more than 20 questions."


def test_a_server_that_stops_answering(space, monkeypatch):
    monkeypatch.setattr(tasks, "REQUEST_LIMIT", 0.2)
    call = run(space, connect(space, ODD), "silent")
    assert (call.status, call.error) == ("error", "The server did not answer in time.")


def test_a_task_to_a_client_without_an_agreement(space):
    server = python_server("odd", SERVER, "undeclared")
    name = connect(space, server)
    assert not space.server(name).has_tasks
    call = run(space, name, "ends")
    assert call.status == "error"
    assert call.error == "The server answered with a task, but it did not say that it supports tasks."
    assert not seen(space, name, "tasks/")
    assert run(space, name, "plain").status == "done"


def test_an_old_protocol_has_no_tasks(space):
    name = connect(space, python_server("odd", SERVER, "legacy"))
    view = space.server(name)
    assert (view.protocol, view.has_tasks) == ("2025-06-18", False)
    call = run(space, name, "ends")
    assert call.status == "error"
    assert call.error == "The server sent an answer that is not valid. content: Field required"


@pytest.mark.parametrize("tool", ["wild_times", "zero_times"])
def test_the_app_does_not_ask_too_often(space, monkeypatch, tool):
    monkeypatch.setattr(tasks, "MIN_PAUSE", 0.5)
    monkeypatch.setattr(tasks, "PAUSE", 0.5)
    name = connect(space, ODD)
    call_id = space.run_tool(name, tool, {})
    time.sleep(1.3)
    assert space.call(call_id).status == "running"
    assert 1 <= len(seen(space, name, "tasks/get")) <= 3
    space.cancel_call(call_id)


@pytest.mark.parametrize(
    ("sent", "pause"),
    [
        *((bad, 2.0) for bad in (None, 0, -1, True, "5", float("nan"), [1])),
        (1, 0.5),
        (3000, 3.0),
        (10**400, 60.0),
        (float("inf"), 60.0),
    ],
)
def test_times_from_a_server(monkeypatch, sent, pause):
    monkeypatch.setattr(tasks, "MIN_PAUSE", 0.5)
    raw = {"taskId": "x", "status": "working"}
    assert tasks.read(raw | {"pollIntervalMs": sent}).pause == pause
    limit = tasks.read(raw | {"ttlMs": sent}).limit
    assert limit == {1: 0.001, 3000: 3.0}.get(sent if isinstance(sent, int) and sent is not True else None, 1800)


@pytest.mark.parametrize("limit", ["ttl", "app"])
def test_a_task_that_never_ends(space, monkeypatch, limit):
    if limit == "app":
        monkeypatch.setattr(tasks, "TASK_LIMIT", 0.4)
    name = connect(space, ODD)
    call_id = space.run_tool(name, "short_life" if limit == "ttl" else "never", {})
    call = settled(space, call_id)
    assert (call.status, call.error) == ("error", "The task did not end within 0.4 seconds.")
    assert call.task.note == tasks.STOPPED
    assert len(seen(space, name, "tasks/cancel")) == 1


def test_a_loud_message_is_cut_and_shows_hidden_characters(space):
    call_id = space.run_tool(connect(space, ODD), "loud", {})
    message = until(lambda: (t := space.call(call_id).task) and t.message)
    assert message.startswith("<b onclick=x>loud</b> \\u202e\\n")
    assert len(message) < 400
    space.cancel_call(call_id)


def test_a_status_without_questions(space):
    assert run(space, connect(space, ODD), "odd_questions").status == "done"


def test_the_log_of_a_task_is_short():
    steps = ()
    for number in range(500):
        steps = tasks._added(steps, "tasks/get", str(number // 2))
    assert (len(steps), steps[-1].times) == (tasks.MAX_STEPS, 2)


# The app and FastMCP


def test_fastmcp_tasks_does_not_take_over(space):
    """Importing it gives every client of this process a tasks extension. The one of this app must stay in charge."""
    import fastmcp_tasks  # noqa: F401

    call = run(space, connect(space, ODD), "ends")
    assert (call.status, call.task.id) == ("done", "ends-1")


def test_the_app_does_not_import_the_server_side():
    code = "import sys, streamlit_mcp_playground.workspaces; print('fastmcp_tasks' in sys.modules)"

    async def go():
        process = await asyncio.create_subprocess_exec(sys.executable, "-c", code, stdout=asyncio.subprocess.PIPE)
        return (await process.communicate())[0].decode().split()

    assert asyncio.run(go()) == ["False"]


def test_the_id_goes_into_the_header(http_server):
    """The specification wants the ID in `Mcp-Name` on each request about a task over HTTP."""
    sent = {}

    async def note(request):
        sent[request.headers["mcp-method"]] = request.headers.get("mcp-name")

    def factory(**options):
        return httpx2.AsyncClient(**options, event_hooks={"request": [note]})

    async def go():
        transport = StreamableHttpTransport(http_server(*EXAMPLE), httpx_client_factory=factory)
        async with Client(transport, extensions=[tasks.TasksClientExtension()]) as client:
            state = tasks.read({"taskId": "abc", "status": "working"})
            task = tasks.Task(
                client, Running(ToolCall("1", "x", "x", {}, "person", "running", datetime.now(UTC))), state
            )
            for method, more in (("tasks/get", {}), ("tasks/cancel", {}), ("tasks/update", {"input_responses": {}})):
                with contextlib.suppress(MCPError):
                    await task._request(method, **more)

    asyncio.run(go())
    assert {k: v for k, v in sent.items() if k.startswith("tasks/")} == dict.fromkeys(
        ("tasks/get", "tasks/cancel", "tasks/update"), "abc"
    )


# The model


def test_the_model_gets_the_result_and_nothing_about_the_task(space):
    name = connect(space, ODD)
    space.policy = "never"
    space.ask_with("go", ScriptedModel(script=lines(use("ends", {}), AIMessage("done"))))
    until(lambda: not space.answering)
    call = next(s for s in space.turns()[-1].steps if isinstance(s, ToolCall))
    assert (call.status, call.server, call.task.id) == ("done", name, "ends-1")
    sent = " ".join(str(m.content) for m in space._history)
    assert "the result" in sent
    assert "ends-1" not in sent


def test_stop_in_the_chat_stops_the_task(space):
    name = connect(space, ODD)
    space.policy = "never"
    space.ask_with("go", ScriptedModel(script=lines(use("asks", {}))))
    call_id = until(space.asks)[0].call_id
    space.stop()
    until(lambda: not space.busy)
    assert space.turns()[-1].status == "stopped"
    call = space.call(call_id)
    assert (call.status, call.task.note) == ("cancelled", tasks.STOPPED)
    assert len(seen(space, name, "tasks/cancel")) == 1
    text = space.export()  # review 8: it had the state before the end of the turn
    assert tasks.STOPPED in text
    assert tasks.STOPPING not in text


def test_a_task_waits_for_the_approval(space):
    name = connect(space)
    space.policy = "always"
    space.ask_with("go", ScriptedModel(script=lines(use("check_shelves", {"seconds": 0}), AIMessage("done"))))
    ask = until(space.asks)[0]
    assert (ask.kind, space.call(ask.call_id).task) == ("approval", None)
    space.answer(Answer(ask.id, "decline"))
    until(lambda: not space.answering)
    assert space.call(ask.call_id).task is None
    assert name


def test_the_export_hides_the_id(space):
    name = connect(space, ODD)
    run(space, name, "ends")
    text = space.export()
    assert "ends-1" not in text
    assert '"status": "completed"' in text


def test_an_unusable_first_answer_raises_a_text_for_the_person():
    with pytest.raises(Refused, match="usable ID"):
        tasks.read({"status": "working"})
