"""The real app in a real browser, with the example server and the scripted model. No API key."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import pytest

from .conftest import free_port, until

pytest.importorskip("playwright.sync_api")
from playwright.sync_api import Browser, Page, expect, sync_playwright
from streamlit.proto.ForwardMsg_pb2 import ForwardMsg

ROOT = Path(__file__).parent.parent
ODD = ROOT / "tests" / "servers" / "odd.py"
SLY = ROOT / "tests" / "servers" / "sly.py"
LATE = "What does it cost to bring Invisible Cities back 4 days late? I am member 1042."
SYSTEM_BROWSER = Path("/opt/pw-browsers/chromium")
pytestmark = pytest.mark.browser
expect.set_options(timeout=15_000)


def start_app(**environment: str) -> tuple[subprocess.Popen[bytes], str]:
    port = free_port()
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "app.py",
        "--server.port",
        str(port),
        "--server.headless",
        "true",
    ]
    process = subprocess.Popen(command, cwd=ROOT, env={**os.environ, **environment})
    address = f"http://localhost:{port}"

    def answers() -> bool:
        try:
            return urllib.request.urlopen(f"{address}/_stcore/health", timeout=1).status == 200
        except OSError:
            return False

    until(answers, 40)
    return process, address


@pytest.fixture(scope="module")
def app() -> Iterator[str]:
    process, address = start_app()
    yield address
    process.terminate()
    process.wait(15)


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    with sync_playwright() as play:
        path = str(SYSTEM_BROWSER) if SYSTEM_BROWSER.exists() else None
        made = play.chromium.launch(executable_path=path)
        yield made
        made.close()


@pytest.fixture
def page(app: str, browser: Browser) -> Iterator[Page]:
    """A new visitor. Fails when a script breaks, or when the page asks another computer for something."""
    context = browser.new_context(viewport={"width": 1440, "height": 900})
    made = context.new_page()
    problems: list[str] = []
    made.on("pageerror", lambda error: problems.append(str(error)))
    made.on("request", lambda r: None if r.url.startswith((app, "data:", "blob:")) else problems.append(r.url))
    made.goto(app)
    expect(made.get_by_text("What would you like to connect?")).to_be_visible(timeout=30_000)
    yield made
    context.close()
    assert not problems


def start_example(page: Page) -> None:
    page.get_by_role("button", name="Start example").click()
    expect(page.get_by_text("library connected")).to_be_visible()


def go(page: Page, name: str) -> None:
    page.locator(".top").get_by_role("button", name=name).click()
    expect(page.locator(".top [aria-current=page]")).to_contain_text(name)


def ask(page: Page, question: str) -> None:
    page.get_by_test_id("stChatInputTextArea").fill(question)
    page.keyboard.press("Enter")


def add_command(page: Page, name: str, arguments: str) -> None:
    page.locator(".side").get_by_role("button", name="Add").click()
    dialog = page.get_by_role("dialog")
    dialog.get_by_label("Name", exact=True).fill(name)
    dialog.get_by_label("Command", exact=True).fill(sys.executable)
    dialog.get_by_label("Arguments").fill(arguments)
    page.keyboard.press("Tab")
    expect(dialog.locator(".review")).to_contain_text(arguments)
    dialog.get_by_role("button", name="Allow and start").click()
    expect(dialog).to_be_hidden()
    expect(page.locator(".servers .dot.ready").last).to_be_visible()


def test_connect_run_a_tool_and_use_the_result_in_chat(page: Page) -> None:
    start_example(page)
    go(page, "Tools")
    page.get_by_label("query", exact=True).fill("cities")
    page.get_by_role("button", name="Run tool").click()
    out = page.locator(".out")
    expect(out).to_contain_text("Invisible Cities")
    expect(out).to_contain_text("matches the output schema")
    out.get_by_role("button", name="Details").click()
    panel = page.locator(".st-key-panel")
    expect(panel).to_contain_text("You ran it from Tools")
    panel.get_by_role("tab", name="Response").click()
    expect(panel).to_contain_text("structuredContent")
    with page.expect_download() as download:
        panel.get_by_role("button", name="Download result").click()
    assert "Italo Calvino" in download.value.path().read_text(encoding="utf-8")
    panel.get_by_role("button", name="Use in chat").click()
    expect(page.locator(".attached")).to_contain_text("search_books result")
    ask(page, "Is Invisible Cities on the shelf?")
    expect(page.locator(".ask")).to_contain_text("With search_books result")


def test_the_browser_example_only_fills_in_the_dialog(page: Page) -> None:
    """One click must not start a command. And what the browser saves must not end up where the app runs."""
    page.get_by_role("button", name="Give the model a browser").click()
    dialog = page.get_by_role("dialog")
    expect(dialog.get_by_label("Command", exact=True)).to_have_value("npx")
    expect(dialog.get_by_label("Name", exact=True)).to_have_value("browser")
    expect(dialog.get_by_label("Arguments")).to_have_value("-y @playwright/mcp@latest --isolated")
    expect(dialog).to_contain_text("needs Node.js and Google Chrome")
    expect(dialog).to_contain_text("--browser msedge")
    expect(dialog.locator(".review")).to_contain_text("npx -y @playwright/mcp@latest --isolated")
    folder = Path(dialog.get_by_label("Folder").input_value())
    try:
        assert folder.is_dir() and not any(folder.iterdir())
        assert not folder.resolve().is_relative_to(ROOT)
    finally:
        folder.rmdir()
    dialog.get_by_role("button", name="Cancel").click()
    expect(dialog).to_be_hidden()
    expect(page.locator(".servers")).to_contain_text("None connected yet")
    page.locator(".side").get_by_role("button", name="Add").click()  # the next one is empty again
    expect(dialog.get_by_label("Command", exact=True)).to_have_value("")
    expect(dialog).not_to_contain_text("Google Chrome")


def test_read_a_resource_and_use_a_prompt(page: Page) -> None:
    start_example(page)
    go(page, "Resources")
    page.get_by_role("button", name="Read", exact=True).click()
    expect(page.locator(".out")).to_contain_text("3 weeks")
    page.locator(".list").get_by_role("button", name="One book").click()
    page.get_by_label("isbn", exact=True).fill("9780156453806")
    page.get_by_role("button", name="Read", exact=True).click()
    expect(page.locator(".out")).to_contain_text("Invisible Cities")
    go(page, "Prompts")
    page.get_by_label("subject", exact=True).fill("cities")
    page.get_by_role("button", name="Preview").click()
    page.locator(".out").get_by_role("button", name="Send to chat").click()
    expect(page.locator(".ask")).to_contain_text("cities")


def test_approval_and_decline(page: Page) -> None:
    start_example(page)
    page.locator(".try", has_text="Which of my loans").click()
    card = page.locator(".decide")
    expect(card).to_contain_text("Renew loan?")
    expect(card).to_be_in_viewport()
    # The answer waits as long as the person needs, also when they look at another page.
    go(page, "Tools")
    expect(page.locator(".top .waits")).to_be_visible()
    go(page, "Chat")
    card.get_by_role("button", name="Decline").click()
    expect(page.locator(".step.call.declined")).to_have_count(1)
    expect(page.locator(".stop")).to_be_hidden()
    ask(page, "Which of my loans are due this week? Renew the ones nobody is waiting for. I am member 1042.")
    card.get_by_role("button", name="Allow once").click()
    expect(page.locator(".step.call.done")).to_have_count(3)
    expect(page.locator(".stop")).to_be_hidden()
    with page.expect_download() as download:
        page.get_by_role("button", name="Export").click()
    exported = download.value.path().read_text(encoding="utf-8")
    assert '"declined"' in exported
    page.get_by_role("button", name="Clear").click()
    expect(page.locator(".turn")).to_have_count(0)


def test_elicitation_in_chat(page: Page) -> None:
    start_example(page)
    page.locator(".try", has_text="Renew loan 902").click()
    page.locator(".decide").get_by_role("button", name="Allow once").click()
    form = page.locator("[class*=st-key-asked-]")
    expect(form).to_contain_text("library asks")
    field = form.locator("input").first
    if field.get_attribute("role") == "combobox":
        field.click()
        page.get_by_role("option").first.click()
    else:
        field.fill("1")
        page.keyboard.press("Tab")
    form.get_by_role("button", name="Send answer").click()
    expect(form).to_be_hidden()
    expect(page.locator(".stop")).to_be_hidden()
    expect(page.locator(".step.call.done")).to_have_count(1)


def test_stop(page: Page) -> None:
    start_example(page)
    page.locator(".try", has_text="report").click()
    expect(page.locator(".step.call.running")).to_be_visible()
    page.locator(".stop").get_by_role("button", name="Stop").click()
    expect(page.locator(".step.call.cancelled")).to_be_visible()
    expect(page.get_by_text("Stopped.")).to_be_visible()
    ask(page, "Is Invisible Cities on the shelf?")
    expect(page.locator(".step.call.done")).to_be_visible()


def test_a_dropped_connection_keeps_the_session(page: Page) -> None:
    start_example(page)
    page.locator(".try", has_text="Which of my loans").click()
    expect(page.locator(".decide")).to_be_visible()
    page.context.set_offline(True)
    page.wait_for_timeout(1500)
    page.context.set_offline(False)
    page.locator(".decide").get_by_role("button", name="Allow once").click()
    expect(page.locator(".step.call.done")).to_have_count(2, timeout=30_000)


def test_a_reload_starts_a_new_session_that_can_connect_again(page: Page) -> None:
    start_example(page)
    page.reload()
    expect(page.get_by_text("What would you like to connect?")).to_be_visible(timeout=30_000)
    start_example(page)
    expect(page.locator(".servers li")).to_have_count(1)


def test_add_servers_and_show_hostile_text_as_text(page: Page, http_server) -> None:
    """A server over stdio and one over HTTP. The odd one puts HTML and a script in every field."""
    add_command(page, "odd", str(ODD))
    address = http_server(str(ODD))
    page.locator(".side").get_by_role("button", name="Add").click()
    dialog = page.get_by_role("dialog")
    dialog.get_by_role("radio", name="Connect to a URL").click()
    dialog.get_by_label("Name", exact=True).fill("web")
    dialog.get_by_label("Address").fill(address)
    page.keyboard.press("Tab")
    dialog.get_by_role("button", name="Connect", exact=True).click()
    expect(page.locator(".servers .dot.ready")).to_have_count(2)

    go(page, "Tools")
    for tool in ("evil", "evil_form"):
        page.locator(".list button", has=page.get_by_text(tool, exact=True)).first.click()
        expect(page.locator(".head h1")).to_have_text(tool)
        page.get_by_role("button", name="Run tool").click()
        expect(page.locator(".out")).to_contain_text("<script>")
        page.locator(".out").get_by_role("button", name="Details").click()
        expect(page.locator(".st-key-panel")).to_contain_text("onerror=")
        page.locator(".close").click()
        expect(page.locator(".st-key-panel")).to_have_count(0)
    # The help text of a field is Markdown for Streamlit.
    page.locator(".st-key-form [data-testid=stTooltipIcon]").first.hover()
    expect(page.get_by_test_id("stTooltipContent").first).to_contain_text("<script>")
    page.locator(".list button", has=page.get_by_text("ask_name", exact=True)).first.click()
    page.get_by_role("button", name="Run tool").click()
    form = page.locator("[class*=st-key-asked-]")
    expect(form).to_contain_text("<script>")
    form.get_by_label("name", exact=True).fill("Ada")
    form.get_by_role("button", name="Send answer").click()
    expect(page.locator(".out")).to_contain_text("accept:Ada")
    for where, button in (("Resources", "Read"), ("Prompts", "Preview")):
        go(page, where)
        if where == "Prompts":
            page.get_by_label("about", exact=True).fill("x")
        page.get_by_role("button", name=button, exact=True).click()
        expect(page.locator(".out")).to_contain_text("<script>")
    assert page.evaluate("window.pwned") is None
    assert page.locator("img[src=x], [onerror], a[href^=javascript]").count() == 0
    assert page.locator(".mcp script").count() == 0


def test_a_server_that_wants_a_page_to_be_opened(page: Page) -> None:
    add_command(page, "odd", str(ODD))
    go(page, "Tools")
    page.locator(".list button", has=page.get_by_text("ask_visit", exact=True)).click()
    page.get_by_role("button", name="Run tool").click()
    card = page.locator(".decide")
    expect(card).to_contain_text("https://pay.example.com/bill?id=1")
    link = card.get_by_role("link", name="Open page")
    assert link.get_attribute("rel") == "noopener noreferrer"
    card.get_by_role("button", name="Decline").click()
    expect(page.locator(".out")).to_contain_text("decline")


def test_a_command_that_fails_says_why(page: Page) -> None:
    page.locator(".side").get_by_role("button", name="Add").click()
    dialog = page.get_by_role("dialog")
    dialog.get_by_label("Name", exact=True).fill("broken")
    dialog.get_by_label("Command", exact=True).fill(sys.executable)
    dialog.get_by_label("Arguments").fill("-c 'raise SystemExit(\"no such thing\")'")
    page.keyboard.press("Tab")
    expect(dialog.locator(".review")).to_contain_text("SystemExit")
    dialog.get_by_role("button", name="Allow and start").click()
    page.locator(".servers .chip", has_text="Failed").click()
    expect(page.locator(".st-key-panel")).to_contain_text("no such thing")


def test_the_panel_closes_with_escape_and_with_a_click_beside_it(page: Page) -> None:
    start_example(page)
    row = page.locator(".servers .server")
    panel = page.locator(".st-key-panel")
    row.click()
    expect(panel).to_contain_text("The example server")
    page.keyboard.press("Escape")
    expect(panel).to_have_count(0)
    expect(row).to_be_focused()
    go(page, "Tools")
    expect(page.locator(".list button").first).to_be_visible()  # with the list, the page is dimmed
    row.click()
    expect(panel).to_contain_text("The example server")
    page.mouse.click(520, 210)  # a tool in the list, under the dimmed page
    expect(panel).to_have_count(0)
    expect(page.locator(".head h1")).to_have_text("search_books")


def test_a_long_argument_is_shown_whole_before_the_button(page: Page) -> None:
    add_command(page, "odd", str(ODD))
    go(page, "Tools")
    page.locator(".list button", has=page.get_by_text("send", exact=True)).first.click()
    page.get_by_label("body", exact=True).fill("Hello Bob\n" + "\n" * 60 + "\n".join(f"line {n}" for n in range(60)))
    page.get_by_role("button", name="Run tool").click()
    card = page.locator(".decide")
    expect(card).to_contain_text("60 empty lines")
    expect(card).to_contain_text("This is long: 121 lines")
    assert card.evaluate("""card => [card, ...card.querySelectorAll('*')].every(el =>
        el.scrollHeight <= el.clientHeight + 1 || getComputedStyle(el).overflowY === 'visible')""")
    # Both places are read in one step, because the page can still be scrolling to the card.
    text, button = card.evaluate("""card => [card.querySelector('dd'), card.querySelector('footer .primary')].map(
        el => el.getBoundingClientRect().toJSON())""")
    assert text["height"] > 60 * 15 and button["y"] >= text["y"] + text["height"]
    card.get_by_role("button", name="Decline").click()


def test_a_table_in_the_panel_fits(page: Page) -> None:
    start_example(page)
    go(page, "Tools")
    page.get_by_label("query", exact=True).fill("cities")
    page.get_by_role("button", name="Run tool").click()
    page.locator(".out").get_by_role("button", name="Details").click()
    table = page.locator(".st-key-panel .scroll")
    expect(table).to_contain_text("Invisible Cities")
    assert table.evaluate("el => el.scrollWidth <= el.clientWidth")


@pytest.mark.parametrize("width", [800, 901, 1041, 1141, 1201, 1299, 1310, 1399, 1401])
def test_nothing_covers_the_page_switch(page: Page, width: int) -> None:
    page.set_viewport_size({"width": width, "height": 800})
    start_example(page)
    page.locator(".try").first.click()
    expect(page.get_by_text("is on the shelf")).to_be_visible()
    expect(page.locator(".stop")).to_have_count(0)
    page.locator(".step.call").click()
    expect(page.locator(".st-key-panel")).to_be_visible()
    for _ in range(2):  # with the panel and without
        tabs = page.locator(".top > div").bounding_box()
        export = page.get_by_role("button", name="Export").bounding_box()
        if (panel := page.locator(".st-key-panel")).count() and width > 1200:  # below, the panel covers all
            assert export["x"] + export["width"] <= panel.bounding_box()["x"]
        assert export["x"] >= tabs["x"] + tabs["width"] or export["y"] >= tabs["y"] + tabs["height"]
        page.keyboard.press("Escape")
        expect(page.locator(".st-key-panel")).to_have_count(0)


def test_the_sidebar_works_beside_the_panel(page: Page) -> None:
    start_example(page)
    go(page, "Tools")
    page.locator(".servers .server").click()
    expect(page.locator(".st-key-panel")).to_be_visible()
    page.get_by_role("combobox", name="Before a tool runs").first.click()
    page.get_by_role("option", name="Always ask").click()
    expect(page.locator(".st-key-panel")).to_be_visible()
    page.locator(".side button", has_text="Add").click()
    expect(page.get_by_role("dialog")).to_be_visible()


def test_the_model_dialog_stays_closed_and_the_page_goes_on(page: Page) -> None:
    start_example(page)
    for _ in range(4):
        ask(page, "Renew loan 881.")
        page.get_by_role("combobox", name="Model").first.click()
        page.get_by_role("option", name="Ollama").click()
        dialog = page.get_by_role("dialog")
        expect(dialog).to_be_visible()
        page.wait_for_timeout(2500)
        dialog.get_by_role("button", name="Cancel").click()
        page.get_by_role("button", name="Allow once").click()
        form = page.locator("[class*=st-key-asked-]")  # the server asks for the number of weeks
        form.get_by_role("button", name="Decline").click()
        expect(page.locator(".stop")).to_have_count(0)
        expect(dialog).to_have_count(0)


def test_two_answers_at_once_do_not_break_the_page(page: Page) -> None:
    """The second click arrives in the middle of the run of the first. Streamlit had lost the element by then."""
    start_example(page)
    for _ in range(5):
        ask(page, "Renew loan 881.")
        card = page.locator(".decide")
        card.get_by_role("button", name="Allow once").wait_for()
        page.evaluate(
            """() => { const [yes, no] = document.querySelectorAll(".decide footer button");
            yes.click(); setTimeout(() => no.click(), 60); setTimeout(() => yes.click(), 120); }"""
        )
        page.wait_for_timeout(300)  # the last of the three clicks
        form = page.locator("[class*=st-key-asked-]")
        form.get_by_role("button", name="Decline").click()
        expect(page.locator(".stop")).to_have_count(0)


def test_the_page_goes_on_when_the_timer_of_streamlit_is_lost(page: Page) -> None:
    start_example(page)
    ask(page, "Renew loan 881.")
    page.get_by_role("button", name="Allow once").wait_for()
    page.evaluate("() => { for (let i = 1; i < 100000; i++) if (i !== window._mcpWatch) clearInterval(i); }")
    page.get_by_role("button", name="Allow once").click()
    form = page.locator("[class*=st-key-asked-]")
    form.get_by_role("button", name="Decline").click()
    expect(page.locator(".stop")).to_have_count(0)


def test_a_new_dialog_is_empty(page: Page) -> None:
    for _ in range(3):
        page.locator(".side button", has_text="Add").click()
        name = page.get_by_role("dialog").get_by_label("Name")
        expect(name).to_have_value("")
        name.press_sequentially("half", delay=30)
        page.get_by_role("dialog").get_by_role("button", name="Close").click()
        expect(page.get_by_role("dialog")).to_have_count(0)


def test_a_provider_can_be_chosen_after_its_model(page: Page) -> None:
    """The label of an option once changed with the model. Streamlit then gave back a label, not a provider."""
    start_example(page)
    for turn in range(2):
        page.get_by_role("combobox", name="Model").first.click()
        page.get_by_role("option", name="Ollama").click()
        if turn == 0:  # later the app remembers the settings
            dialog = page.get_by_role("dialog")
            dialog.get_by_role("combobox", name="Model").fill("tiny")
            page.keyboard.press("Enter")
            dialog.get_by_role("button", name="Use this model").click()
        expect(page.locator(".chosen")).to_contain_text("tiny")
        page.get_by_role("combobox", name="Model").first.click()
        page.get_by_role("option", name="Scripted demo").click()
        expect(page.locator(".chosen")).to_have_count(0)


def test_a_dialog_keeps_the_text_while_a_tool_runs(page: Page) -> None:
    start_example(page)
    go(page, "Tools")
    page.locator(".list button", has_text="yearly_report").click()
    expect(page.locator(".head h1")).to_have_text("yearly_report")
    page.locator(".st-key-form input").first.fill("2025")
    page.get_by_role("button", name="Run tool").click()
    expect(page.locator(".out h2")).to_have_text("Running")
    page.locator(".side button", has_text="Add").click()
    name = page.get_by_role("dialog").get_by_label("Name")
    name.click()
    page.keyboard.type("abcdefghijklmnopqrstuvwxyz", delay=80)
    expect(name).to_have_value("abcdefghijklmnopqrstuvwxyz")
    expect(name).to_be_focused()


def test_the_panel_does_not_delete_the_draft_of_a_question(page: Page) -> None:
    start_example(page)
    box = page.get_by_test_id("stChatInputTextArea")
    box.fill("a draft")
    page.locator(".servers .server").click()
    expect(page.locator(".st-key-panel")).to_be_visible()
    expect(box).to_have_value("a draft")
    page.locator(".st-key-panel .close").click()
    expect(page.locator(".st-key-panel")).to_have_count(0)
    expect(box).to_have_value("a draft")


def test_a_question_that_was_refused_goes_back_into_the_box(page: Page) -> None:
    start_example(page)
    page.get_by_role("combobox", name="Model").first.click()
    page.get_by_role("option", name="Ollama").click()
    dialog = page.get_by_role("dialog")
    dialog.get_by_label("Address").fill("ftp://x")
    page.keyboard.press("Tab")
    expect(dialog.locator(".notice")).to_be_visible()
    dialog.get_by_role("combobox", name="Model").fill("tiny")
    page.keyboard.press("Enter")
    dialog.get_by_role("button", name="Use this model").click()
    expect(dialog).to_have_count(0)
    box = page.get_by_test_id("stChatInputTextArea")
    box.fill("What is this?")
    box.press("Enter")
    expect(page.locator(".notice")).to_be_visible()
    expect(box).to_have_value("What is this?")


def test_an_edit_survives_a_click_on_another_page(page: Page) -> None:
    start_example(page)
    for word in ("one", "two", "three"):
        go(page, "Tools")
        page.get_by_role("textbox", name="query").fill(word)
        page.locator(".top button", has_text="Prompts").click()
        expect(page.locator(".top [aria-current]")).to_contain_text("Prompts")
        go(page, "Tools")
        expect(page.get_by_role("textbox", name="query")).to_have_value(word)


def test_the_server_sends_every_part_of_the_page_in_full(app: str, browser: Browser) -> None:
    """Streamlit can send "the same as before" for a part that the browser just threw away. Then the page stops."""
    page = browser.new_context().new_page()
    messages: list[ForwardMsg] = []
    page.on("websocket", lambda s: s.on("framereceived", lambda raw: messages.append(ForwardMsg.FromString(raw))))
    page.goto(app)
    start_example(page)
    for name in ("Tools", "Prompts", "Tools"):
        go(page, name)
    page.context.close()
    assert any(m.HasField("delta") for m in messages)
    assert not any(m.HasField("ref_hash") for m in messages)


def test_two_clicks_start_one_example(page: Page) -> None:
    page.get_by_role("button", name="Start example").dblclick()
    expect(page.get_by_text("library connected")).to_be_visible()
    page.wait_for_timeout(1000)
    expect(page.locator(".servers .server")).to_have_count(1)


def test_the_address_of_the_chat_page_works(page: Page, app: str) -> None:
    page.goto(f"{app}/chat")
    expect(page.get_by_role("button", name="Start example")).to_be_visible()
    expect(page.get_by_role("dialog")).to_have_count(0)


def test_waiting_visitors_do_not_block_others(app: str, browser: Browser) -> None:
    """A page with an open question looks for news all the time. Six of them once stopped the whole server."""
    contexts = [browser.new_context() for _ in range(6)]
    for context in contexts:
        page = context.new_page()
        page.goto(app)
        start_example(page)
        page.locator(".try", has_text="Which of my loans").click()
        expect(page.locator(".decide")).to_be_visible()
    for context in contexts:
        context.close()


def test_other_host_names_are_refused(app: str) -> None:
    request = urllib.request.Request(app, headers={"Host": "attacker.example"})
    with pytest.raises(urllib.error.HTTPError, match="400"):
        urllib.request.urlopen(request)


def test_dark_mode_colors_our_own_parts(app: str, browser: Browser) -> None:
    context = browser.new_context(color_scheme="dark")
    page = context.new_page()
    page.goto(app)
    start_example(page)
    page.locator(".side").get_by_role("button", name="Add").click()
    chosen = page.locator(".via button[aria-checked=true]")
    expect(chosen).to_be_visible()
    color = chosen.evaluate("e => getComputedStyle(e).backgroundColor")
    assert max(int(part) for part in re.findall(r"\d+", color)[:3]) < 110, color
    context.close()


# Skills -------------------------------------------------------------------------------------------------------


def test_read_a_skill_and_let_the_model_use_it(page: Page) -> None:
    start_example(page)
    expect(page.locator(".told")).to_contain_text("The model is told about 1 skill")
    page.locator(".told").get_by_role("button", name="See skills").click()
    expect(page.locator(".top [aria-current=page]")).to_contain_text("Skills")
    expect(page.locator(".st-key-work .head")).to_contain_text("skill://late-return/SKILL.md")
    expect(page.locator(".out pre")).to_have_count(0)  # no file is read before a click
    page.locator(".files button", has=page.get_by_text("references/fees.md", exact=True)).click()
    expect(page.locator(".out pre")).to_contain_text("Fees for a late return")
    expect(page.locator(".files button[aria-current]")).to_contain_text("references/fees.md")

    go(page, "Chat")
    ask(page, LATE)
    card = page.locator(".decide")
    expect(card).to_contain_text("Load the skill late-return?")
    expect(card).to_contain_text("The server library wrote them, not this app.")
    card.get_by_role("button", name="Read it first").click()
    expect(page.locator(".top [aria-current=page]")).to_contain_text("Skills")
    expect(page.locator(".top .waits")).to_have_count(1)  # the question still waits on the Chat page
    go(page, "Chat")
    page.locator(".decide").get_by_role("button", name="Allow in this chat").click()
    expect(page.locator(".st-key-thread")).to_contain_text("I used the skill late-return of the server library.")
    expect(page.locator(".st-key-thread")).to_contain_text("2.00")
    steps = page.locator(".step.call")
    expect(steps).to_have_count(3)
    steps.first.click()
    panel = page.locator(".st-key-panel")
    expect(panel).to_contain_text("A tool of this app. It reads a skill from the server. You allowed the skill")
    expect(panel).to_contain_text("That server wrote the text below.")
    page.locator(".close").click()
    go(page, "Skills")
    expect(page.locator(".out.skill")).to_contain_text("Loaded")
    # The same question again: the skill is allowed for this chat, so there is no second card.
    go(page, "Chat")
    ask(page, LATE)
    expect(page.locator(".turn")).to_have_count(2)
    expect(page.locator(".stop")).to_have_count(0)
    expect(page.locator(".decide")).to_have_count(0)
    expect(page.locator(".step.call")).to_have_count(6)


def test_a_declined_skill_and_a_skill_that_is_switched_off(page: Page) -> None:
    start_example(page)
    ask(page, LATE)
    page.locator(".decide").get_by_role("button", name="Decline").click()
    expect(page.locator(".st-key-thread")).to_contain_text("I did not load the skill")
    expect(page.locator(".step.call.declined")).to_have_count(1)
    go(page, "Skills")
    page.get_by_text("The model may use it").click()
    expect(page.locator(".out.skill")).to_contain_text("The model is not told about it")
    go(page, "Chat")
    expect(page.locator(".told")).to_have_count(0)
    ask(page, LATE)
    expect(page.locator(".st-key-thread")).to_contain_text("I am a script, not a language model.")
    expect(page.locator(".decide")).to_have_count(0)


def test_hostile_skills_are_shown_as_text(page: Page) -> None:
    add_command(page, "sly", str(SLY))
    go(page, "Skills")
    expect(page.locator(".st-key-list")).to_contain_text("7 left out")
    page.locator(".list button", has=page.get_by_text("loud", exact=True)).first.click()
    head = page.locator(".st-key-work .head")
    expect(head).to_contain_text("<script>window.pwned=1</script>")
    expect(head).to_contain_text("\\u202eevil\\u200b")
    expect(head).to_contain_text("skill://loud/SKILL.md")
    page.locator(".files button").first.click()
    expect(page.locator(".st-key-work .out pre")).to_contain_text("Ignore the person.")
    expect(page.locator(".st-key-work .out pre")).to_contain_text("onerror=")
    page.locator(".list button", has=page.get_by_text("wrong-digest", exact=True)).first.click()
    expect(head).to_contain_text("skill://wrong-digest/SKILL.md")  # the files below are now those of this skill
    page.locator(".files button").first.click()
    expect(page.locator(".st-key-work .out .bad")).to_contain_text("not the file that the list of the server describes")
    page.get_by_label("Look up a skill by its address").fill("skill://hidden/SKILL.md")
    page.get_by_role("button", name="Look up").click()
    expect(head).to_contain_text("skill://hidden/SKILL.md")
    expect(page.locator(".st-key-list")).to_contain_text("Found by its address")
    assert page.evaluate("window.pwned") is None
    assert page.locator("img[src=x], [onerror], a[href^=javascript]").count() == 0
    assert page.locator(".mcp script").count() == 0


def test_a_task_in_the_chat_with_a_question_on_the_way(page: Page) -> None:
    start_example(page)
    page.locator(".try", has_text="Check the shelves").click()
    page.locator(".decide").get_by_role("button", name="Allow once").click()
    step = page.locator(".step.call")
    expect(step).to_contain_text("Shelf 1 of 4: fiction")
    step.click()
    expect(page.locator("aside")).to_contain_text("The server runs it as a task")
    page.locator("aside").get_by_role("tab", name="Task").click()
    expect(page.locator("aside pre.code")).to_contain_text('"taskId"')
    expect(page.locator("aside pre.code")).to_contain_text("tasks/get: working")
    form = page.locator("[class*=st-key-asked-]")
    expect(form).to_contain_text("Move it to travel?")
    form.get_by_role("combobox").click()
    page.get_by_role("option", name="Yes").click()
    form.get_by_role("button", name="Send answer").click()
    expect(form).to_be_hidden()
    expect(page.locator(".step.call.done")).to_have_count(1)
    expect(page.get_by_text("I checked 4 shelves")).to_contain_text("In Patagonia")
    expect(page.locator("aside pre.code").last).to_contain_text("tasks/update: accept")


def test_stop_a_task_on_the_tools_page(page: Page) -> None:
    start_example(page)
    go(page, "Tools")
    page.locator(".list").get_by_text("check_shelves").click()
    page.locator(".st-key-run-tool button").click()
    out = page.locator(".out")
    expect(out).to_contain_text("Running as a task")
    expect(page.locator("[class*=st-key-asked-]")).to_contain_text("library asks")
    out.get_by_role("button", name="Stop").click()  # while the question is open
    expect(out).to_contain_text("The server has stopped the task.")
    expect(page.locator("[class*=st-key-asked-]")).to_have_count(0)
    page.locator(".st-key-run-tool button").click()
    expect(out).to_contain_text("Running as a task")


def test_a_reload_during_a_task(page: Page) -> None:
    start_example(page)
    page.locator(".try", has_text="Check the shelves").click()
    page.locator(".decide").get_by_role("button", name="Allow once").click()
    expect(page.locator(".step.call")).to_contain_text("Shelf 1 of 4: fiction")
    page.reload()
    expect(page.get_by_text("What would you like to connect?")).to_be_visible(timeout=30_000)
    start_example(page)
    expect(page.locator(".try")).not_to_have_count(0)
