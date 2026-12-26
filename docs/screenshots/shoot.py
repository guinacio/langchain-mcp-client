"""Makes the screenshots of the README from the running app: uv run python docs/screenshots/shoot.py

It starts the app, adds the example server over stdio and over HTTP, and uses the scripted model.
"""

import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import Browser, Page, sync_playwright

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
APP, SERVER = 8630, 8631
LATE = "What does it cost to bring Invisible Cities back 4 days late? I am member 1042."
LOANS = "Which of my loans are due this week? Renew the ones nobody is waiting for. I am member 1042."


def open_app(browser: Browser, **options) -> Page:
    size = {"width": 1440, "height": 900} | options.pop("size", {})
    page = browser.new_page(viewport=size, device_scale_factor=2, **options)
    page.goto(f"http://localhost:{APP}")
    page.wait_for_selector(".first")
    return page


def save(page: Page, name: str) -> None:
    page.mouse.move(700, 5)
    page.wait_for_timeout(900)
    page.screenshot(path=HERE / f"{name}.png")


def connect(page: Page) -> None:
    page.click("text=Start example")
    page.wait_for_selector("text=library connected")
    page.click(".side >> text=Add")
    page.click(".via >> text=Connect to a URL")
    page.fill("[aria-label=Name]", "branch")
    page.fill("[aria-label=Address]", f"http://127.0.0.1:{SERVER}/mcp")
    page.keyboard.press("Tab")
    page.wait_for_timeout(500)
    page.click(".st-key-dialog-ok button")
    page.wait_for_function("document.querySelectorAll('.dot.ready').length == 2")


def chat(page: Page) -> None:
    connect(page)
    page.click(".try >> nth=0")
    page.wait_for_selector("text=is on the shelf")
    page.wait_for_selector(".stop", state="detached")
    page.fill("[data-testid=stChatInputTextArea]", LOANS)
    page.keyboard.press("Enter")
    page.wait_for_selector(".decide")


def main() -> None:
    example = [sys.executable, "-m", "streamlit_mcp_playground.example_server", "--http", "--port", str(SERVER)]
    app = [sys.executable, "-m", "streamlit", "run", "app.py", "--server.port", str(APP), "--server.headless", "true"]
    running = [subprocess.Popen(command, cwd=ROOT) for command in (example, app)]
    path = os.environ.get("CHROMIUM") or ("/opt/pw-browsers/chromium" if Path("/opt/pw-browsers").exists() else None)
    try:
        for _ in range(100):
            try:
                urllib.request.urlopen(f"http://localhost:{APP}/_stcore/health", timeout=1)
                break
            except OSError:
                time.sleep(0.2)
        with sync_playwright() as play:
            browser = play.chromium.launch(executable_path=path)
            page = open_app(browser)
            save(page, "first-run")
            chat(page)
            page.click(".turn >> nth=1 >> .step.call >> nth=0")
            page.wait_for_selector(".st-key-panel")
            save(page, "chat")
            page.click(".close")
            page.click(".side >> text=Add")
            page.fill("[aria-label=Name]", "notes")
            page.fill("[aria-label=Command]", "uvx")
            page.fill("[aria-label=Arguments]", "notes-server --folder ./notes")
            page.fill("[aria-label='Environment variables to pass']", "NOTES_TOKEN")
            page.keyboard.press("Tab")
            page.wait_for_selector(".review")
            save(page, "add-server")
            page.click(".st-key-dialog-cancel button")
            page.click(".top >> text=Tools")
            page.fill("[aria-label=query]", "cities")
            page.keyboard.press("Tab")
            page.click(".st-key-run-tool button")
            page.wait_for_selector(".out table")
            save(page, "tools")
            page = open_app(browser)
            page.click("text=Start example")
            page.wait_for_selector("text=library connected")
            page.click(".top >> text=Skills")
            page.click(".files button >> nth=0")
            page.wait_for_selector(".out pre")
            save(page, "skills")
            page.click(".top >> text=Chat")
            page.fill("[data-testid=stChatInputTextArea]", LATE)
            page.keyboard.press("Enter")
            page.wait_for_selector(".decide")
            save(page, "skill-ask")
            page.click("text=Allow in this chat")
            page.wait_for_selector("text=I used the skill")
            page.wait_for_selector(".stop", state="detached")
            page.click(".step.call >> nth=0")
            page.wait_for_selector(".st-key-panel")
            save(page, "skill-chat")
            page = open_app(browser)
            page.click("text=Start example")
            page.click(".try >> text=Check the shelves")
            page.click("text=Allow once")
            page.wait_for_selector("text=Shelf 1 of 4")
            page.click(".step.call >> nth=0")
            page.click("aside >> role=tab[name=Task]")
            page.wait_for_selector("text=Move it to travel?")
            save(page, "task-chat")
            page = open_app(browser)
            page.click("text=Start example")
            page.wait_for_selector("text=library connected")
            page.click(".top >> text=Tools")
            page.click("text=check_shelves")
            page.click(".st-key-run-tool button")
            page.wait_for_selector("text=Shelf 2 of 4")
            save(page, "task-running")
            page.click(".out >> text=Stop")
            page.wait_for_selector("text=The server has stopped the task")
            page.click(".out >> text=Details")
            page.click("aside >> role=tab[name=Task]")
            save(page, "task-stopped")
            page = open_app(browser, color_scheme="dark")
            chat(page)
            page.click(".turn >> nth=1 >> .step.call >> nth=0")
            save(page, "chat-dark")
            page = open_app(browser, size={"width": 1024, "height": 768})
            chat(page)
            save(page, "chat-small")
            browser.close()
    finally:
        for process in running:
            process.terminate()


if __name__ == "__main__":
    main()
