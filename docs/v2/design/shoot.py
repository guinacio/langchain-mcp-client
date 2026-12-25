"""Take the screenshots of one direction. Usage: python shoot.py <direction> <port>, with the app running."""

import os
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

which, port = sys.argv[1:3]
out = Path(__file__).parent / which
url = f"http://localhost:{port}/"
CLIPPED = """() => [...document.querySelectorAll('.mcp *, button, label, p')].filter(e => {
  const s = getComputedStyle(e);
  return e.clientWidth && e.scrollWidth > e.clientWidth + 1 && s.overflowX !== 'visible' && s.overflowX !== 'auto';
}).map(e => e.className + ':' + e.textContent.slice(0, 40))"""
remote = set()


def shot(browser, name, path="", clicks=(), dark=False, size=(1440, 900), ready=".mcp nav"):
    page = browser.new_page(
        viewport={"width": size[0], "height": size[1]}, color_scheme="dark" if dark else "light"
    )
    page.on("request", lambda r: remote.add(r.url) if "localhost" not in r.url and r.url.startswith("http") else None)
    page.on("console", lambda m: print(name, m.text[:90], m.location.get("url")) if m.type == "error" else None)
    page.goto(url + path)
    page.wait_for_selector(ready)
    page.wait_for_timeout(900)
    for click in clicks:
        page.click(click)
        page.wait_for_timeout(700)
    page.mouse.move(size[0] - 4, size[1] - 4)
    page.evaluate("document.fonts.ready")
    page.wait_for_timeout(300)
    page.screenshot(path=out / f"{name}.png")
    wide = page.evaluate("document.querySelector('.stMain').scrollWidth > document.querySelector('.stMain').clientWidth")
    print(which, name, "errors", page.locator(".stException").count(), "clipped", page.evaluate(CLIPPED), "sideways", wide)
    page.close()


with sync_playwright() as p:
    b = p.chromium.launch(executable_path=os.environ.get("CHROMIUM"))
    details = ['.mcp [data-act="open:c2"]']
    shot(b, "chat", clicks=details, ready=".decide")
    shot(b, "chat-dark", clicks=details, dark=True, ready=".decide")
    shot(b, "chat-small", size=(1024, 768), ready=".decide")
    shot(b, "tools", "tools", ready=".out")
    shot(b, "add-server", clicks=['.mcp [data-act="add"]'])
    shot(b, "first-run", "?state=empty", ready=".first")
    b.close()
print(which, "remote requests:", remote or "none")
