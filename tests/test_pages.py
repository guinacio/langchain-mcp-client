"""The pages, run by Streamlit's own test tool. No browser. These also run on Windows and macOS."""

from __future__ import annotations

import re
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from streamlit_mcp_playground import forms, models, render, skills
from streamlit_mcp_playground.security import Refused
from streamlit_mcp_playground.types import Answer, Ask, ModelChoice, StdioServer
from streamlit_mcp_playground.ui import form, session, view

from .conftest import connect, finished, python_server, until

ODD = str(Path(__file__).parent / "servers" / "odd.py")
SLY = str(Path(__file__).parent / "servers" / "sly.py")
LATE = "What does it cost to bring Invisible Cities back 4 days late? I am member 1042."
sys.path.insert(0, str(Path(__file__).parent))
pytestmark = pytest.mark.page


class Page:
    """One page session. `trees` has what our component got in the last run."""

    def __init__(self, monkeypatch) -> None:
        self.trees: dict[str, view.Node] = {}

        def record(node, key, on_act) -> None:
            self.trees[key] = node
            view.view(node, key, on_act)

        monkeypatch.setattr(session, "draw", record)

        def script() -> None:
            from streamlit_mcp_playground.app import main

            main()

        self.test = AppTest.from_function(script, default_timeout=30)
        self.run()

    def run(self, **state) -> None:
        for key, value in state.items():
            self.test.session_state[key] = value
        self.trees.clear()
        self.test.run()
        assert not self.test.exception, self.test.exception

    @property
    def space(self):
        return session.runtime().workspace(self.test.session_state["wid"])

    def text(self, key: str) -> str:
        return self.trees[key].text() if key in self.trees else ""

    def widget(self, kind: str, label: str):
        return next(w for w in getattr(self.test, kind) if w.label == label)

    def click(self, label: str) -> None:
        self.trees.clear()
        self.widget("button", label).click()
        self.test.run()
        assert not self.test.exception, self.test.exception


@pytest.fixture
def page(monkeypatch):
    made = Page(monkeypatch)
    yield made
    for server in made.space.servers():
        made.space.remove(server.server.name)


def test_first_run_offers_the_example_and_no_question_box(page):
    assert "What would you like to connect?" in page.text("first")
    assert page.test.chat_input[0].disabled


def test_run_a_tool_by_hand(page):
    connect(page.space)
    page.run(goto="tools")
    assert "search_books" in page.text("tool-list")
    page.widget("text_input", "query").set_value("cities")
    page.click("Run tool")
    call = finished(page.space, page.test.session_state["last"]["library", "search_books"])
    # `subject` and `on_shelf` were not filled in. v1 sent made-up values for such fields.
    assert call.arguments == {"query": "cities", "limit": 5}
    page.run()
    assert "Invisible Cities" in page.text("out")
    assert "matches the output schema" in page.text("out")


def test_a_required_field_is_asked_for_and_nothing_runs(page):
    connect(page.space)
    page.run(goto="tools")
    page.click("Run tool")
    assert "query" in page.text("problems")
    assert not page.test.session_state["last"]


def test_form_values_survive_other_pages_and_the_json_editor(page):
    connect(page.space)
    page.run(goto="tools")
    page.widget("text_input", "query").set_value("cities")
    page.run()
    page.run(goto="chat")
    page.run(goto="tools")
    assert page.widget("text_input", "query").value == "cities"
    page.click("Edit as JSON")
    assert '"query": "cities"' in page.test.text_area[0].value
    page.test.text_area[0].set_value('{"query": "left", "nope": 1}')
    page.click("Run tool")
    assert "problems" in page.trees or page.test.session_state["last"]


def test_read_a_resource_and_a_template(page):
    connect(page.space)
    page.run(goto="resources")
    page.click("Read")
    until(lambda: all(f.status != "running" for f in page.space._fetches.values()))
    page.run()
    assert "3 weeks" in page.text("fetched")
    page.run(resource=("library", "library://books/{isbn}"))
    page.click("Read")
    assert "isbn is required" in page.text("problems")
    page.widget("text_input", "isbn").set_value("9780156453806")
    page.click("Read")
    until(lambda: all(f.status != "running" for f in page.space._fetches.values()))
    page.run()
    assert "Invisible Cities" in page.text("fetched")


def test_preview_a_prompt(page):
    connect(page.space)
    page.run(goto="prompts")
    page.widget("text_input", "subject").set_value("history")
    page.click("Preview")
    until(lambda: all(f.status != "running" for f in page.space._fetches.values()))
    page.run()
    assert "history" in page.text("fetched")


def test_a_chat_turn_with_approval(page):
    connect(page.space)
    page.run()
    page.test.chat_input[0].set_value("Renew loan 881.").run()
    until(lambda: page.space.asks() or not page.space.answering)
    page.run()
    asked = [text for key in page.trees if key.startswith("ask-") for text in [page.text(key)]]
    assert asked and "renew_loan" in asked[0] and "881" in asked[0]


def test_a_question_says_how_much_there_is_to_read():
    """60 empty lines hid the end of a text, right above the button."""
    body = "Hello Bob\n" + "\n" * 60 + "the secret" + " " * 500 + "x"
    look = render.whole({"body": body})
    assert "60 empty lines" in look.text() and "500 spaces" in look.text() and "the secret" in look.text()
    assert "62 lines, 585 characters" in look.text()
    assert "long" in render.whole({"body": "x" * 5000}).text()
    short = render.whole({"body": "a\n\nb\n    c"})
    assert "long" not in short.text() and "a\n\nb\n    c" in short.text()
    twice = render.whole({"a\u200b": 1, "a\\u200b": 2}).text()  # two names that look the same
    assert "1" in twice and "2" in twice


def test_only_the_app_can_show_a_sign_in(page):
    """Any connected server got a sign-in button in the side panel, and it did not show its address."""
    name = connect(page.space, python_server("odd", str(ODD)))
    address = "https://login.example/authorize?x=1"
    asks = page.space._asks
    for kind, shown in (("url", False), ("sign_in", True)):
        ask = Ask(asks.new_id(), kind, name, None, "Please", url=address)
        page.space._loop.submit(asks.ask(ask))
        until(lambda: page.space.asks())
        page.run(open=("server", name))
        panel = page.trees["panel-view"]
        assert ("Open sign-in page" in panel.text()) is shown
        assert ("/authorize?x=1" in panel.text()) is shown
        assert ("Sign in?" in page.text(f"ask-{ask.id}")) is shown
        if shown:
            assert "login.example" in [n.text() for n in walk(panel) if n.tag == "b"]
        page.space.answer(Answer(ask.id, "cancel"))
        until(lambda: not page.space.asks())


def test_a_failed_turn_shows_no_traceback(page):
    connect(page.space)
    page.space.ask("hello", ModelChoice("anthropic", "no-such-model", key="wrong-key-1234567890"))
    until(lambda: not page.space.answering, 40)
    page.run()
    said = page.text("end-0")
    assert "This turn failed" in said
    assert "Traceback" not in said and "wrong-key-1234567890" not in said


def test_the_command_must_be_seen_before_it_is_allowed(page):
    """The review box and the button use the same fingerprint. A change needs a second look."""
    page.run(adding="stdio")
    page.widget("text_input", "Name").set_value("odd")
    page.widget("text_input", "Command").set_value(sys.executable)
    page.widget("text_input", "Arguments").set_value(f"'{ODD}'" if sys.platform != "win32" else f'"{ODD}"')
    page.click("Allow and start")  # typed and clicked in one step: nobody saw the command yet
    assert "Check it again" in page.text("problem")
    assert not page.space.servers()
    assert "odd.py" in page.text("review")
    page.click("Allow and start")
    until(lambda: (v := page.space.server("odd")) and v.status == "ready")


def test_commands_are_off_on_a_shared_copy(page, monkeypatch):
    from dataclasses import replace

    monkeypatch.setattr(page.space, "rules", replace(page.space.rules, allow_stdio=False, shared=True))
    page.run(adding="stdio")
    assert "Commands are off" in page.text("off")
    assert not [b for b in page.test.button if b.label == "Allow and start"]
    page.run(adding="http")
    assert "OAuth" not in page.widget("selectbox", "Sign in with").options


def test_the_model_dialog_never_shows_a_key_of_the_environment(page, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-from-the-environment")
    from streamlit_mcp_playground import models

    monkeypatch.setattr(models, "list_models", lambda *_: ["model-a"])
    page.widget("selectbox", "Model").select("anthropic").run()
    assert "sk-from-the-environment" not in str(page.test.main) + str(page.test.sidebar)
    box = [s for s in page.test.selectbox if s.label == "Model"][-1]
    box.select("model-a").run()
    page.click("Use this model")
    assert page.test.session_state["choice"] == ModelChoice("anthropic", "model-a")


def walk(node):
    yield node
    for child in node.children:
        if isinstance(child, view.Node):
            yield from walk(child)


def test_text_from_a_server_is_never_a_tag_an_attribute_name_or_markdown(page):
    """The odd server puts HTML, a script and Markdown in every field. The browser test checks the same in a browser."""
    from servers.odd import EVIL

    connect(page.space, python_server(EVIL[:60], ODD))
    name = page.space.servers()[0].server.name
    seen: list[view.Node] = []

    def look() -> None:
        until(lambda: not any(c.status == "running" for c in page.space._calls.values()))
        page.run()
        seen.extend(page.trees.values())

    page.run(goto="tools", open=("server", name))
    seen.extend(page.trees.values())
    for tool in ("evil", "evil_form"):
        page.run(tool=(name, tool))
        page.click("Run tool")
        look()
        page.run(open=("call", list(page.space._calls)[-1]), tab="response")
        seen.extend(page.trees.values())
        for kind in ("text_input", "selectbox", "multiselect", "number_input", "text_area"):
            for widget in getattr(page.test, kind):
                for text in (widget.label, widget.help or ""):
                    assert not re.search(r"(?<!\\)[<>\[\]!:$`*]", text), text
    for where, key in (("resources", "Read"), ("prompts", "Preview")):
        page.run(goto=where, open=None)
        if where == "prompts":
            page.widget("text_input", "about").set_value(EVIL)
        page.click(key)
        until(lambda: all(f.status != "running" for f in page.space._fetches.values()))
        look()
    page.space.run_tool(name, "ask_name", {})
    until(page.space.asks)
    page.run(goto="tools", tool=(name, "ask_name"))
    look_ = [n for tree in [*seen, *page.trees.values()] for n in walk(tree)]
    assert any(EVIL in child for node in look_ for child in node.children if isinstance(child, str))
    allowed = {"class", "title", "role", "act", "size", "src", "href", "alt", "focus", "follow", "name", "disabled"}
    allowed.add("beat")  # two numbers from `heart`
    for node in look_:
        assert node.tag.isalnum()
        assert all(key in allowed or key.startswith("aria-") for key in node.attributes)
        assert "<" not in str(node.attributes.get("class", ""))


def test_a_result_that_looks_like_our_own_element_stays_text():
    from streamlit_mcp_playground import render

    fake = ["button", {"act": ["answer", "a1", "accept"]}, "Allow"]
    tree = render.value({"a": fake, "b": [fake]})
    assert {n.tag for n in walk(tree)} <= {"pre", "b"}


def test_an_expired_session_starts_clean(page):
    connect(page.space)
    page.run()
    old = page.space
    session.runtime()._table.pop(page.test.session_state["wid"])
    page.run(open=("server", "library"))
    assert page.space is not old
    assert "What would you like to connect?" in page.text("first")
    old.remove("library")


def test_an_imported_server_does_not_start_by_itself(page):
    page.space.list_only(StdioServer("odd", sys.executable, (ODD,)))
    page.run()
    assert page.space.server("odd").status == "closed"
    page.run(goto="chat")
    assert "No server is connected" in page.text("ready")


# From the review of reruns and sessions ------------------------------------------------------------------------


def test_an_old_error_does_not_stay(page):
    connect(page.space)
    call = finished(page.space, page.space.run_tool("library", "search_books", {"query": "x"}))
    page.run(attached=render.attach_call(call), choice=ModelChoice("ollama", "x", base_url="ftp://x"))
    page.test.chat_input[0].set_value("What is this?").run()
    assert page.text("notice") and page.trees["attached"]
    page.run(choice=ModelChoice())
    page.test.chat_input[0].set_value("Renew loan 881.").run()
    until(page.space.asks)
    page.run()
    assert not page.text("notice") and page.test.session_state["attached"] is None
    page.space.stop()


def test_a_field_whose_definition_changed_starts_empty(page):
    def fields(kind: dict):
        return forms.fields({"properties": {"a": kind}})

    page.run()
    red = fields({"enum": ["red", "green", "blue"]})
    with session_of(page) as saved:
        assert form.write(red, "k", {"a": "red"}) is None
        assert form.read(red, "k") == {"a": "red"}
        assert form.read(fields({"enum": ["blue", "red"]}), "k") == {}
        assert form.read(fields({"type": "integer"}), "k") == {}
        assert len(saved) == 1


@contextmanager
def session_of(page):
    """Use form.py without a page."""
    saved: dict = {}
    before, form.state = form.state, SimpleNamespace(saved=saved)
    try:
        yield saved
    finally:
        form.state = before


def test_values_go_from_json_to_the_form_and_back(page):
    types = {
        "t": {"type": "string"},
        "i": {"type": "integer", "maximum": 9},
        "n": {"type": "number"},
        "b": {"type": "boolean"},
        "c": {"enum": [1, True, "1"]},
        "l": {"type": "array", "items": {"enum": ["x", "y"]}},
        "j": {"type": "object"},
    }
    found = forms.fields({"properties": types})
    good = {"t": "a", "i": 3, "n": 1.5, "b": False, "c": True, "l": ["y"], "j": {"k": [1]}}
    with session_of(page) as saved:
        assert form.write(found, "k", good) is None
        assert forms.arguments(found, form.read(found, "k")) == (good, [])
        before = dict(saved)
        for name, bad in {"t": 5, "i": 10, "n": "x", "b": 1, "c": 2, "l": ["z"], "other": 1}.items():
            assert form.write(found, "k", {**good, name: bad}) == name
        assert saved == before


def test_the_json_editor_keeps_its_text(page):
    connect(page.space)
    page.run(goto="tools", tool=("library", "search_books"))
    page.click("Edit as JSON")
    page.widget("text_area", "Arguments as JSON").set_value('{"query": "dune", "nope": 1}').run()
    page.click("Edit as form")
    assert "nope" in page.text("notice")
    page.run(goto="prompts")
    page.run(goto="tools")
    box = page.widget("text_area", "Arguments as JSON")
    assert "nope" in box.value
    box.set_value('{"query": "dune"}').run()
    page.click("Edit as form")
    assert page.widget("text_input", "query").value == "dune"


def test_an_expired_session_says_so_and_forgets_its_results(page):
    connect(page.space)
    call = finished(page.space, page.space.run_tool("library", "search_books", {"query": "x"}))
    page.run(last={("library", "search_books"): call.id}, open=("call", call.id))
    session.runtime().loop.call(page.space.close(), timeout=20)
    page.run()
    assert "session ended" in page.text("notice")
    assert not page.test.session_state["last"] and page.test.session_state["open"] is None


def test_a_failed_list_of_models_is_not_asked_for_again(page, monkeypatch):
    asked = []

    def fail(choice, _rules):
        asked.append(choice.base_url)
        raise Refused("no list")

    monkeypatch.setattr(models, "list_models", fail)
    page.run(setup="ollama")
    page.run()
    page.run()
    assert len(asked) == 1 and "no list" in page.text("problem")
    page.widget("text_input", "Address").set_value("http://127.0.0.1:1").run()
    assert len(asked) == 2


def test_a_click_that_no_run_handled_still_counts_but_not_for_something_else(page):
    """Another run can stop the one that has the click. Then only the note of the click is left."""
    connect(page.space)
    key = "arg|library|cover_image"
    page.run(goto="tools", tool=("library", "cover_image"))
    now = time.monotonic()
    for pressed, runs in (
        (("run-tool", (key, False), now - 60), False),
        (("run-tool", ("arg|library|cancel_hold", False), now), False),
        (("run-tool", (key, False), now), True),
    ):
        page.space.pressed = pressed
        page.run()
        assert page.space.pressed is None
        assert (("library", "cover_image") in page.test.session_state["last"] or bool(page.text("problems"))) is runs


# Skills -------------------------------------------------------------------------------------------------------


def show_file(page, server: str, uri: str, path: str) -> None:
    """What a click on a file of a skill does."""
    fetch = page.space.read_skill_file(server, uri, path)
    until(lambda: page.space.fetched(fetch).status != "running")
    key = skills.key(page.space.skill(server, uri))
    page.run(skill=(server, uri), skill_file=path, last={("skill", server, uri): (fetch, path, key)})


def test_the_skills_page_lists_a_skill_and_shows_a_file(page):
    connect(page.space)
    page.run(goto="skills")
    assert "late-return" in page.text("skill-list")
    assert "skill://late-return/SKILL.md" in page.text("skill-head")
    assert "Not loaded. The model asks you first." in page.text("skill-about")
    assert "fetched" not in page.trees  # nothing is read before the person asks for it
    assert page.space._fetches == {}
    show_file(page, "library", "skill://late-return/SKILL.md", "references/fees.md")
    assert "Fees for a late return" in page.text("fetched")
    assert "Skills 1" in page.text("nav")


def test_an_old_read_is_not_shown_for_another_file_or_a_changed_skill(page):
    connect(page.space)
    uri = "skill://late-return/SKILL.md"
    page.run(goto="skills")
    show_file(page, "library", uri, "references/fees.md")
    assert "Fees for a late return" in page.text("fetched")
    last = page.test.session_state["last"]["skill", "library", uri]
    page.run(skill_file=None)  # the skill was selected again
    assert "fetched" not in page.trees
    page.run(skill_file="references/fees.md", last={("skill", "library", uri): (last[0], last[1], "another entry")})
    assert "fetched" not in page.trees


def test_the_switch_of_a_skill_changes_what_the_model_is_told(page):
    connect(page.space)
    page.run()
    assert "told about 1 skill" in page.text("skills-told")
    page.run(goto="skills")
    page.test.toggle[0].set_value(False).run()
    until(lambda: page.space.shelf.off)
    page.run()
    assert "The model is not told about it" in page.text("skill-about")
    assert page.space.offered_skills() == []
    page.run(goto="chat")
    assert "skills-told" not in page.trees


def test_a_skill_question_in_the_chat(page):
    connect(page.space)
    page.run()
    page.test.chat_input[0].set_value(LATE).run()
    until(lambda: page.space.asks() or not page.space.answering)
    page.run()
    asked = [page.text(key) for key in page.trees if key.startswith("ask-")]
    assert asked and "Load the skill late-return?" in asked[0]
    assert "Allow in this chat" in asked[0] and "wrote them, not this app" in asked[0]
    ask = page.space.asks()[0]
    page.run(goto="skills", skill=(ask.server, ask.skill.uri))  # what "Read it first" does. The question stays.
    assert page.test.session_state["page"] == "skills"
    assert page.space.asks() == (ask,)
    page.space.answer(Answer(ask.id, "accept"))
    until(lambda: not page.space.answering)
    page.run(goto="chat")
    assert "2.00" in " ".join(page.space.turns()[-1].texts)
    page.run(goto="skills")
    assert "Loaded" in page.text("skill-about")


def test_hostile_skills_are_text_and_bad_ones_are_named(page):
    from servers.sly import EVIL

    connect(page.space, python_server("sly", SLY))
    page.run(goto="skills", skill=("sly", "skill://loud/SKILL.md"))
    listed = page.text("skill-list")
    assert "7 left out" in listed and "made" in listed
    nodes = [n for tree in page.trees.values() for n in walk(tree)]
    texts = [child for node in nodes for child in node.children if isinstance(child, str)]
    assert any("<script>window.pwned=1</script>" in text for text in texts)
    assert not any("\u202e" in text for text in texts)  # shown as \u202e, never as the character
    assert EVIL not in page.widget("toggle", "The model may use it").label
    for node in nodes:
        assert node.tag.isalnum()
    show_file(page, "sly", "skill://wrong-digest/SKILL.md", "SKILL.md")
    assert "not the file that the list of the server describes" in page.text("fetched")
    page.run(skill=("sly", "skill://made/SKILL.md"))
    assert "does not load this skill" in page.text("skill-files")
    assert not page.test.toggle
    page.widget("text_input", "Look up a skill by its address").set_value("skill://hidden/SKILL.md")
    page.click("Look up")
    until(lambda: all(f.status != "running" for f in page.space._fetches.values()))
    page.run()
    page.run()
    assert "Found by its address" in page.text("skill-list")
    assert "hidden" in page.text("skill-head")
    page.widget("text_input", "Look up a skill by its address").set_value("skill://zzz/SKILL.md")
    page.click("Look up")
    until(lambda: all(f.status != "running" for f in page.space._fetches.values()))
    page.run()
    assert "has no skill" in page.text("skill-found")


def test_a_selected_skill_that_is_gone_does_not_break_the_page(page):
    name = connect(page.space)
    session_state = {"skill": ("library", "skill://gone/SKILL.md"), "skill_file": "x.md"}
    page.run(goto="skills", **session_state)
    assert "late-return" in page.text("skill-head")
    page.space.disconnect(name)
    page.run()
    assert "No skills yet" in page.text("none")


# Tasks


def test_a_task_by_hand_with_its_status_its_question_and_its_result(page):
    connect(page.space)
    page.run(goto="tools", tool=("library", "check_shelves"))
    page.widget("number_input", "seconds").set_value(4)
    page.click("Run tool")
    call_id = page.test.session_state["last"]["library", "check_shelves"]
    until(lambda: page.space.call(call_id).task)
    page.run(open=("call", call_id), tab="task")
    assert "Running as a task" in page.text("out")
    assert "You ran it from Tools. The server runs it as a task" in page.text("panel-view")
    assert page.space.call(call_id).task.id in page.text("panel-view")
    until(page.space.asks)
    page.run()
    assert "Waiting for your answer" in page.text("out")
    page.space.answer(Answer(page.space.asks()[0].id, "decline"))
    finished(page.space, call_id)
    page.run()
    assert "matches the output schema" in page.text("out")
    assert "tasks/update: decline" in page.text("panel-view")


def test_the_panel_says_whether_the_server_runs_tasks(page):
    file = str(Path(__file__).parent / "servers" / "tasks.py")
    for name, mode, text in (("new", "", "Yes"), ("plain", "undeclared", "No"), ("old", "legacy", "2026-07-28")):
        connect(page.space, python_server(name, file, mode))
        page.run(open=("server", name))
        assert re.search(rf"Tasks\W*(No, they need protocol )?{text}", page.text("panel-view"))


def test_a_loud_task_is_text(page):
    file = str(Path(__file__).parent / "servers" / "tasks.py")
    connect(page.space, python_server("odd", file))
    call_id = page.space.run_tool("odd", "loud", {})
    until(lambda: (t := page.space.call(call_id).task) and t.message)
    page.run(open=("call", call_id), tab="task", goto="tools", tool=("odd", "loud"), last={("odd", "loud"): call_id})
    for key in ("out", "panel-view"):
        assert "<b onclick=x>" in page.text(key)
        assert all(node.tag != "b" or "onclick" not in str(node.attributes) for node in walk(page.trees[key]))
    page.space.cancel_call(call_id)


def test_the_task_tab_is_gone_for_a_call_that_is_no_task(page):
    connect(page.space)
    call_id = page.space.run_tool("library", "search_books", {"query": "x"})
    finished(page.space, call_id)
    page.run(open=("call", call_id), tab="task")
    assert "tools/call" in page.text("panel-view")
    assert "taskId" not in page.text("panel-view")
