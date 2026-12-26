"""Chat turns with a scripted model. Most of the problems of v1 were here."""

import json
import time
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from mcp.types import ImageContent

from streamlit_mcp_playground import agent
from streamlit_mcp_playground.scripted import QUESTIONS, ScriptedModel, demo, lines, use
from streamlit_mcp_playground.security import Refused
from streamlit_mcp_playground.types import Answer, Attachment, ModelChoice, ModelStep, ToolCall

from .conftest import connect, python_server, until

ODD = python_server("odd", str(Path(__file__).parent / "servers" / "odd.py"))


def turn(space):
    until(lambda: not space.answering)
    return space.turns()[-1]


def calls(view) -> list[ToolCall]:
    return [s for s in view.steps if isinstance(s, ToolCall)]


def say(space, question, *replies, **options):
    space.ask_with(question, ScriptedModel(script=lines(*replies), **options))


def test_a_tool_runs_once_when_the_stream_breaks(space):
    """v1 problem 1: the whole turn ran a second time, so the tool ran twice."""
    name = connect(space, ODD)
    space.policy = "never"
    say(space, "go", use("delete_row", {"row": 7}), AIMessage("one two three four"), fail_after_words=2)
    view = turn(space)
    assert (view.status, view.error) == ("failed", "ConnectionError: the stream broke")
    assert [c.status for c in calls(view)] == ["done"]
    assert view.texts == ("one two",)
    call = space.run_tool(name, "delete_row", {"row": 8})
    assert "2 in total" in until(lambda: space.call(call).status == "done" and space.call(call)).content[0].text


def test_the_trace_has_arguments_result_and_times(space):
    """v1 problem 2: the trace had no arguments."""
    connect(space)
    say(space, "go", use("search_books", {"query": "gene", "limit": 1}), AIMessage("done"))
    view = turn(space)
    assert [type(s) for s in view.steps] == [ModelStep, ToolCall, ModelStep]
    call = calls(view)[0]
    assert call.arguments == {"query": "gene", "limit": 1}
    assert call.structured["books"][0]["title"] == "The Selfish Gene"
    assert (call.schema_ok, call.caller, call.asked) == (True, "model", False)
    assert all(s.duration_ms is not None for s in view.steps)
    assert [s.offset_ms for s in view.steps] == sorted(s.offset_ms for s in view.steps)
    assert space.call(call.id) == call


def test_the_model_gets_the_whole_conversation(space):
    """v1 problems 3 and 4: only the last question was sent."""
    seen = []

    def script(messages, _tools):
        seen.append([m.text for m in messages])
        return AIMessage(f"answer {len(seen)}")

    for question in ("first", "second"):
        space.ask_with(question, ScriptedModel(script=script))
        turn(space)
    assert seen[1] == ["first", "answer 1", "second"]
    space.clear()
    assert space.turns() == []
    space.ask_with("third", ScriptedModel(script=script))
    turn(space)
    assert seen[2] == ["third"]


@pytest.mark.parametrize("text", ["The list is []", "[]", "{}", '```json\n{"a": []}\n```'])
def test_no_answer_disappears(space, text):
    """v1 problem 5: an answer that ends in [] was dropped."""
    say(space, "go", AIMessage(text))
    assert turn(space).texts == (text,)


@pytest.mark.parametrize("action", ["accept", "decline"])
def test_approval(space, action):
    connect(space)
    say(space, "go", use("renew_loan", {"loan_id": 881, "weeks": 1}, text="May I?"), AIMessage("ok"))
    ask = until(space.asks)[0]
    waiting = calls(space.turns()[-1])[0]
    assert (ask.kind, ask.arguments, ask.tool.name) == ("approval", {"loan_id": 881, "weeks": 1}, "renew_loan")
    assert (waiting.id, waiting.status) == (ask.call_id, "waiting")
    assert space.answer(Answer(ask.id, action))
    assert not space.answer(Answer(ask.id, "accept"))  # one answer only
    call = calls(turn(space))[0]
    assert (call.status, call.asked) == ("done" if action == "accept" else "declined", True)
    left = space.run_tool("library", "list_loans", {"member_id": 1042})
    dues = until(lambda: space.call(left).status == "done" and space.call(left)).structured["loans"]
    told = next(m for m in space._history if isinstance(m, ToolMessage))
    assert ("declined" in told.text) is (action == "decline")
    assert len(dues) == 3


def test_policy_always_and_never(space):
    connect(space)
    space.policy = "always"
    say(space, "go", use("search_books", {"query": "x"}), AIMessage("ok"))
    space.answer(Answer(until(space.asks)[0].id, "accept"))
    assert calls(turn(space))[0].asked
    space.clear()
    space.policy = "never"
    say(space, "go", use("cancel_hold", {"hold_id": 52}), AIMessage("ok"))
    assert (calls(turn(space))[0].status, calls(space.turns()[-1])[0].asked) == ("done", False)


def test_a_server_asks_during_a_chat(space):
    connect(space, ODD)
    space.policy = "never"
    say(space, "go", use("ask_name", {}), AIMessage("ok"))
    ask = until(space.asks)[0]
    assert ask.call_id == calls(space.turns()[-1])[0].id
    space.answer(Answer(ask.id, "accept", {"name": "Ada"}))
    assert calls(turn(space))[0].content[0].text == "accept:Ada"


@pytest.mark.parametrize("when", ["approval", "call", "text"])
def test_stop(space, when):
    connect(space)
    slow = use("yearly_report", {"year": 2025, "seconds": 60})
    renew = use("renew_loan", {"loan_id": 881, "weeks": 1})
    replies = {"approval": [renew], "call": [slow], "text": [AIMessage("word " * 500)]}[when]
    say(space, "go", *replies, AIMessage("never"), word_pause=0.02 if when == "text" else 0)
    ready = {
        "approval": space.asks,
        "call": lambda: any(c.status == "running" for c in calls(space.turns()[-1])),
        "text": lambda: space.turns()[-1].texts,
    }[when]
    until(ready)
    space.stop()
    view = turn(space)
    assert view.status == "stopped"
    assert [c.status for c in calls(view)] == ([] if when == "text" else ["cancelled"])
    assert not space.asks()
    # The history is still valid: each tool call has an answer, and the next turn works.
    said = [c["id"] for m in space._history if isinstance(m, AIMessage) for c in m.tool_calls]
    answered = [m.tool_call_id for m in space._history if isinstance(m, ToolMessage)]
    assert said == answered
    if when == "text":
        assert space._history[-1].text.startswith("word")
    space.ask_with("again", ScriptedModel(script=lambda m, _t: AIMessage(f"{len(m)} messages")))
    assert turn(space).status == "done"


def test_one_turn_at_a_time(space):
    say(space, "go", AIMessage("word " * 200), word_pause=0.02)
    with pytest.raises(Refused, match="not finished"):
        say(space, "go", AIMessage("x"))
    space.stop()


def test_the_model_makes_a_mistake(space):
    connect(space)
    say(space, "go", use("no_such_tool", {}), use("search_books", {"wrong": 1}, "2"), AIMessage("sorry"))
    view = turn(space)
    assert [(c.tool, c.status) for c in calls(view)] == [("no_such_tool", "error"), ("search_books", "error")]
    assert view.status == "done"


def test_two_calls_in_one_step(space):
    connect(space)
    both = AIMessage(
        "",
        tool_calls=[
            {"name": "renew_loan", "args": {"loan_id": 881, "weeks": 1}, "id": "a"},
            {"name": "renew_loan", "args": {"loan_id": 902, "weeks": 1}, "id": "b"},
        ],
    )
    say(space, "go", both, AIMessage("ok"))
    asks = until(lambda: len(space.asks()) == 2 and space.asks())
    by_loan = {a.arguments["loan_id"]: a for a in asks}
    space.answer(Answer(by_loan[902].id, "decline"))
    space.answer(Answer(by_loan[881].id, "accept"))
    assert {c.arguments["loan_id"]: c.status for c in calls(turn(space))} == {881: "done", 902: "declined"}


def together(*wanted: tuple[str, dict]) -> AIMessage:
    """Several calls in one step."""
    return AIMessage("", tool_calls=[{"name": n, "args": a, "id": f"c{i}"} for i, (n, a) in enumerate(wanted)])


def test_a_call_waits_for_the_earlier_ones_of_its_step(space):
    """A browser gave a picture of the old page, while the person still thought about the click to the new one."""
    connect(space, ODD)
    say(space, "go", together(("delete_row", {"row": 1}), ("count_deleted", {})), AIMessage("ok"))
    ask = until(space.asks)[0]
    time.sleep(0.5)
    assert [c.status for c in calls(space.turns()[-1])] == ["waiting"]
    space.answer(Answer(ask.id, "accept"))
    view = turn(space)
    assert [(c.tool, c.status) for c in calls(view)] == [("delete_row", "done"), ("count_deleted", "done")]
    assert calls(view)[1].content[0].text == "1 deleted"
    assert calls(view)[1].offset_ms >= calls(view)[0].offset_ms + calls(view)[0].duration_ms


@pytest.mark.parametrize("first", ["accept", "decline"])
def test_an_allowed_call_runs_after_the_earlier_ones(space, first):
    connect(space, ODD)
    say(space, "go", together(("delete_row", {"row": 1}), ("delete_row", {"row": 2})), AIMessage("ok"))
    asks = {a.arguments["row"]: a for a in until(lambda: len(space.asks()) == 2 and space.asks())}
    space.answer(Answer(asks[2].id, "accept"))
    time.sleep(0.5)
    assert [c.status for c in calls(space.turns()[-1])] == ["waiting", "waiting"]
    space.answer(Answer(asks[1].id, first))
    found = {c.arguments["row"]: c.content[0].text if c.content else c.status for c in calls(turn(space))}
    done = {1: "deleted 1, 1 in total", 2: "deleted 2, 2 in total"}
    assert found == (done if first == "accept" else {1: "declined", 2: "deleted 2, 1 in total"})


def test_a_stop_ends_a_call_that_waits_for_its_turn(space):
    connect(space, ODD)
    say(space, "go", together(("delete_row", {"row": 1}), ("delete_row", {"row": 2})), AIMessage("never"))
    asks = {a.arguments["row"]: a for a in until(lambda: len(space.asks()) == 2 and space.asks())}
    space.answer(Answer(asks[2].id, "accept"))
    until(lambda: len(space.asks()) == 1)
    space.stop()
    view = turn(space)
    assert (view.status, [c.status for c in calls(view)]) == ("stopped", ["cancelled", "cancelled"])


def test_calls_that_only_read_run_together(space):
    connect(space)
    report = [("yearly_report", {"year": year, "seconds": 1.5}) for year in (2024, 2025)]
    say(space, "go", together(*report), AIMessage("ok"))
    first, second = calls(turn(space))
    assert (first.status, second.status) == ("done", "done")
    assert second.offset_ms < first.offset_ms + first.duration_ms


def test_a_declined_call_tells_the_model_that_nothing_happened(space):
    """A model that only read "declined" said that it had created the file."""
    connect(space, ODD)
    say(space, "go", use("delete_row", {"row": 1}), AIMessage("ok"))
    space.answer(Answer(until(space.asks)[0].id, "decline"))
    turn(space)
    (told,) = (m for m in space._history if isinstance(m, ToolMessage))
    assert told.status == "error"
    assert "declined" in told.text and "did not run" in told.text and "nothing was changed" in told.text


def test_an_endless_model_is_stopped(space, monkeypatch):
    monkeypatch.setattr(agent, "MAX_STEPS", 8)
    connect(space)
    space.ask_with("go", ScriptedModel(script=lambda m, _t: use("search_books", {"query": "x"}, str(len(m)))))
    assert "without a final answer" in turn(space).error


def test_equal_and_odd_tool_names(space):
    first, second, odd = connect(space), connect(space), connect(space, ODD)
    names = [o.alias for o in agent.offer([space._connections[n] for n in (first, second, odd)])]
    assert "library__search_books" in names
    assert "library-2__search_books" in names
    assert "odd_name" in names  # the tool is called odd.name
    assert len(names) == len(set(names))
    space.policy = "never"
    say(space, "go", use("library-2__search_books", {"query": "gene"}), use("odd_name", {}, "2"), AIMessage("ok"))
    assert [(c.server, c.tool) for c in calls(turn(space))] == [("library-2", "search_books"), ("odd", "odd.name")]


def test_what_the_model_gets(space):
    connect(space, ODD)
    space.policy = "never"
    say(space, "go", use("many_kinds", {}), use("crash", {}, "2"), AIMessage("ok"))
    turn(space)
    many, crash = (m for m in space._history if isinstance(m, ToolMessage))
    assert [b["type"] for b in many.content] == ["text"] * 4  # no links or files that a provider would fetch
    assert crash.status == "error"


def test_an_attached_result_reaches_the_model(space):
    seen = []
    space.ask_with("x", ScriptedModel(script=lines(AIMessage("x"))))
    turn(space)
    space.ask("What is this?", ModelChoice(), Attachment("library", "search_books result", '{"a": 1}'))
    view = turn(space)
    seen = [m.text for m in space._history if isinstance(m, HumanMessage)]
    assert view.question == "What is this?"
    assert '{"a": 1}' in seen[-1]


@pytest.mark.parametrize("question", QUESTIONS)
def test_the_demo_knows_its_questions(space, question):
    connect(space)
    model = demo().model_copy(update={"pause": 0, "word_pause": 0})
    space.ask_with(question, model)

    def step():
        for ask in space.asks():
            fields = ask.schema["properties"] if ask.kind == "form" else {}
            space.answer(Answer(ask.id, "accept", {"weeks": 1} if "weeks" in fields else {"move": True}))
        return not space.answering

    until(step)
    view = space.turns()[-1]
    assert view.status == "done"
    assert calls(view)
    assert "script" not in view.texts[-1]


def test_export_has_no_secret(space, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env-0123456789")
    connect(space)
    choice = ModelChoice("openai", "x", key="sk-typed-0123456789")
    space._hidden.add(choice.key)
    say(space, "is it sk-env-0123456789 or sk-typed-0123456789?", AIMessage("no"))
    turn(space)
    text = space.export()
    assert "sk-env-0123456789" not in text
    assert "sk-typed-0123456789" not in text
    data = json.loads(text)
    assert data["chat"][0]["texts"] == ["no"]
    assert "sk-typed" not in repr(choice)


def test_provider_errors_do_not_show_the_key(space):
    space._hidden.add("sk-typed-0123456789")
    say(space, "go", ValueError("bad key sk-typed-0123456789"))
    assert turn(space).error == "ValueError: bad key (hidden)"


@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize(("blocks", "size"), [(50, 90_000), (1, 5_000_000), (5000, 0)])
def test_a_large_result_is_cut_as_a_whole(space, fail, blocks, size):
    """The limit was for each block, and an error had none."""
    connect(space, ODD)
    space.policy = "never"
    got = []

    def script(messages, _tools):
        got[:] = [m for m in messages if isinstance(m, ToolMessage)]
        return AIMessage("done") if got else use("flood", {"blocks": blocks, "size": size, "fail": fail})

    space.ask_with("go", ScriptedModel(script=script))
    assert turn(space).status == "done"
    if size:
        assert 90_000 < len(got[0].text) < 101_000 and "(cut:" in got[0].text
    assert len(str(got[0].content)) < 700_000 and got[0].status == ("error" if fail else "success")


def test_a_long_error_message_is_cut():
    blocks = agent._limited([agent._text("x" * 300_000)])
    assert len(blocks[0].text) == agent.MAX_TEXT and "300,001" in blocks[1].text
    picture = ImageContent(type="image", data="A" * 9_000_000, mime_type="image/png")
    assert [b.type for b in agent._limited([picture] * 5)] == ["image", "image", "text"]
