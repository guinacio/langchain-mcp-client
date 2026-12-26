"""What the Skills page and the question about a skill show. All of it is text from a server, drawn as text."""

from __future__ import annotations

import json

from . import skills
from .render import clip, item_head, many, tile
from .security import visible
from .types import Ask, ServerView, SkillInfo
from .ui.view import Node, button, h, icon

IGNORED = "The app does not follow this. A skill cannot change when a tool call is asked for."


def size(info: SkillInfo) -> str:
    if info.dynamic:
        return "Files made on demand"
    return f"{many(len(info.files), 'file')}, {sum(f.size for f in info.files):,} bytes"


def skill_list(servers: list[ServerView], selected: tuple[str, str] | None) -> Node:
    """One section for each server, like the lists of resources and prompts."""
    sections = []
    for view in servers:
        rows = tuple(
            button(
                "two",
                ["skill", view.server.name, info.uri],
                h("span", {}, h("b", {}, info.name), h("small", {}, "" if info.listed else "Found by its address")),
                h("code", {}, visible(skills.path_of(info), lines=False)),
                title=visible(info.uri, lines=False),
                **{"aria-current": "true" if selected == (view.server.name, info.uri) else None},
            )
            for info in view.skills
        )
        none = h("p", {"class": "quiet"}, "This server lists no skills.") if not rows else None
        head = h("h3", {}, tile(view), h("em", {}, view.server.name), h("span", {"class": "n"}, len(view.skills)))
        note = h("p", {"class": "quiet"}, clip(view.skills_note, 600)) if view.skills_note else None
        sections.append(h("section", {}, head, rows, none, note))
    return h("div", {"class": "list"}, tuple(sections))


def head(view: ServerView, info: SkillInfo) -> Node:
    return item_head(view, info.name, visible(info.uri, lines=False), visible(info.description))


def about(info: SkillInfo, state: str) -> Node:
    """The fields of SKILL.md as the server lists them, and where the skill stands in this chat."""
    rows = [("In this chat", state), ("Files", size(info))]
    for key, value in info.frontmatter.items():
        if key in {"name", "description"}:
            continue
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
        text = clip(visible(text), 2000)
        rows.append(
            (clip(visible(str(key), lines=False), 80), f"{text}\n{IGNORED}" if key == "allowed-tools" else text)
        )
    cells = tuple(h("div", {}, h("dt", {}, key), h("dd", {}, text)) for key, text in rows)
    return h("section", {"class": "out skill"}, h("dl", {"class": "fields"}, cells))


def files(server: str, info: SkillInfo, selected: str | None) -> Node:
    if info.dynamic:
        text = "The server makes the files of this skill on demand. The app has nothing to check them against, "
        return h("p", {"class": "quiet"}, text + "so it does not load this skill.")
    rows = tuple(
        button(
            "two",
            ["skill_file", server, info.uri, file.path],
            h("span", {}, h("b", {}, visible(file.path, lines=False)), h("small", {}, f"{file.size:,} bytes")),
            h("code", {}, file.digest),
            title=visible(file.uri, lines=False),
            **{"aria-current": "true" if selected == file.path else None},
        )
        for file in info.files
    )
    title = h("h3", {}, h("em", {}, "Files"), h("span", {"class": "n"}, len(info.files)))
    note = "Select a file to read it. Each file is checked against its size and SHA-256 in the list of the server."
    return h("div", {"class": "list files"}, h("section", {}, title, rows, h("p", {"class": "quiet"}, note)))


def offered(count: int) -> Node | None:
    """On the Chat page: the model is told about skills. The person should know that."""
    if not count:
        return None
    text = f"The model is told about {many(count, 'skill')} of the connected servers. It asks you before it loads one."
    return h("p", {"class": "quiet told"}, icon("skills"), text, button("link", ["go", "skills"], "See skills"))


def approval(ask: Ask, view: ServerView | None) -> Node:
    """The model wants to load a skill. The person sees who wrote it and what it says about itself."""
    info = ask.skill or SkillInfo("", "", "", {})
    text = (
        "The model will read the instructions of this skill and can follow them. "
        f"The server {ask.server} wrote them, not this app. It can then also read the other files of the skill."
    )
    return h(
        "section",
        {"class": "decide", "focus": ask.id},
        h(
            "header",
            {},
            tile(view),
            h(
                "div",
                {},
                h("h3", {}, f"Load the skill {info.name}?"),
                h("p", {}, h("code", {}, visible(info.uri, lines=False)), f" on {ask.server}. {size(info)}."),
            ),
            h("span", {"class": "chip"}, icon("skills"), "Instructions from a server"),
        ),
        h("dl", {"class": "fields"}, h("div", {}, h("dt", {}, "description"), h("dd", {}, visible(info.description)))),
        h("p", {"class": "quiet"}, text),
        h(
            "footer",
            {},
            button("btn primary", ["answer", ask.id, "accept"], "Allow in this chat"),
            button("btn", ["answer", ask.id, "decline"], "Decline"),
            button("link", ["see_skill", ask.server, info.uri], "Read it first"),
        ),
    )
