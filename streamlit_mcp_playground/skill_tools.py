"""How a model uses skills in a chat: two tools of this app, and what the person decided about each skill.

A server never gets a general "read any resource" tool here. The model can load a skill that is in the list of a
connected server, after the person allowed that, and then read the files that the entry of that skill lists.
See docs/v3/plan.md, section 5.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from . import skills
from .connections import Connection
from .security import Refused, visible
from .types import SkillInfo

READ_SKILL, READ_FILE = "read_skill", "read_skill_file"
NAMES = frozenset({READ_SKILL, READ_FILE})
Key = tuple[str, str]  # the name of the server in this app, and the address of the skill


class Shelf:
    """What one browser session decided about skills, and which skills its chat works with."""

    def __init__(self) -> None:
        self.off: set[Key] = set()  # the model is not told about these and cannot load them
        self.allowed: dict[Key, str] = {}  # the person allowed it for this chat. The value is `skills.key`.
        self.held: dict[Key, SkillInfo] = {}  # the entry that the chat works with, as it was when it was loaded

    def new_chat(self) -> None:
        self.allowed.clear()
        self.held.clear()

    def forget(self, server: str) -> None:
        """The server is gone. A later one with the same name is another server."""
        for table in (self.off, self.allowed, self.held):
            for key in [key for key in table if key[0] == server]:
                table.discard(key) if isinstance(table, set) else table.pop(key)

    def usable(self, server: str, info: SkillInfo) -> bool:
        return not info.dynamic and (server, info.uri) not in self.off


class _Load(BaseModel):
    server: str = Field(description="The server of the skill, as in the list of skills.")
    uri: str = Field(description="The address of the skill, as in the list of skills. It ends in /SKILL.md.")


class _File(BaseModel):
    server: str = Field(description="The server of the skill.")
    skill: str = Field(description="The address of the loaded skill. It ends in /SKILL.md.")
    path: str = Field(description="The path of the file inside the skill, such as references/fees.md.")


async def _never(**_: Any) -> str:  # the trace answers these calls itself, so that each one is recorded
    raise Refused("This tool runs only in a chat.")


Ask = Callable[[str, SkillInfo], Awaitable[bool]]


class SkillTools:
    """The skills of one turn."""

    def __init__(self, connections: Callable[[], dict[str, Connection]], shelf: Shelf) -> None:
        self._connections, self._shelf = connections, shelf
        self._one_at_a_time = asyncio.Lock()  # so that two calls for one skill ask the person once
        self.offered = [
            (name, info)
            for name, connection in connections().items()
            if connection.view.status == "ready"
            for info in connection.view.skills
            if shelf.usable(name, info)
        ]

    @property
    def system_prompt(self) -> str:
        return skills.catalogue(self.offered)

    def tools(self) -> list[BaseTool]:
        if not self.offered:
            return []
        load = "Load a skill that an MCP server offers. It returns the instructions of the skill (its SKILL.md)."
        file = "Read one more file of a skill that was loaded with read_skill."
        return [
            StructuredTool.from_function(coroutine=_never, name=READ_SKILL, description=load, args_schema=_Load),
            StructuredTool.from_function(coroutine=_never, name=READ_FILE, description=file, args_schema=_File),
        ]

    async def run(self, name: str, arguments: dict[str, Any], ask: Ask) -> str:
        """The result for the model. Raises Refused with a text for the model when the call cannot be done."""
        wanted = {k: v for k, v in arguments.items() if isinstance(v, str)}
        if name == READ_SKILL:
            async with self._one_at_a_time:
                return await self._load(wanted.get("server", ""), wanted.get("uri", ""), ask)
        return await self._file(wanted.get("server", ""), wanted.get("skill", ""), wanted.get("path", ""))

    def _connection(self, server: str) -> Connection:
        connection = self._connections().get(server)
        if connection is None or connection.view.status != "ready":
            raise Refused("There is no connected server with this name. Use a server from the list of skills.")
        return connection

    async def _load(self, server: str, uri: str, ask: Ask) -> str:
        connection = self._connection(server)
        info = self._listed(connection, server, uri)
        if info is None:
            raise Refused("This server has no skill with this address that you may load. Use the list of skills.")
        if self._shelf.allowed.get((server, uri)) != skills.key(info):
            if not await ask(server, info):
                text = "The person did not allow this skill, so it was not loaded. "
                raise Refused(text + "Do not try it again unless they ask. Answer without it, or say that you cannot.")
            # The answer was for this entry on this connection.
            if self._connections().get(server) is not connection or self._listed(connection, server, uri) != info:
                raise Refused("The server changed this skill in the meantime, so it was not loaded. Try it again.")
            self._shelf.allowed[(server, uri)] = skills.key(info)
        main = skills.resolve(info, info.uri)
        if main is None:
            raise Refused("The server does not list the SKILL.md of this skill, so it cannot be loaded.")
        try:
            body = await skills.read(connection.client, info, main)
        except skills.Changed as error:
            await self._again(connection, uri)
            raise Refused(f"{error} The skill was not loaded. Call read_skill again to get the new one.") from None
        self._shelf.held[(server, uri)] = info
        return skills.loaded_text(server, info, skills.shown(body) or "(SKILL.md is not text.)")

    async def _file(self, server: str, uri: str, path: str) -> str:
        connection = self._connection(server)
        info = self._shelf.held.get((server, uri))
        allowed = info is not None and self._shelf.allowed.get((server, uri)) == skills.key(info)
        if info is None or not allowed or not self._shelf.usable(server, info):
            raise Refused("This skill is not loaded. Load it with read_skill first.")
        file = skills.resolve(info, path)
        if file is None:
            names = ", ".join(visible(f.path, lines=False) for f in info.files[:100])
            raise Refused(f"The skill has no file with this path. Its files: {names}")
        try:
            content = await skills.read(connection.client, info, file)
        except skills.Changed as error:
            self._shelf.held.pop((server, uri), None)
            await self._again(connection, uri)
            raise Refused(f"{error} The skill changed on the server. Call read_skill again.") from None
        return skills.file_text(server, info, file, content)

    def _listed(self, connection: Connection, server: str, uri: str) -> SkillInfo | None:
        found = next((info for info in connection.view.skills if info.uri == uri), None)
        return found if found and self._shelf.usable(server, found) else None

    @staticmethod
    async def _again(connection: Connection, uri: str) -> None:
        """A file is not what the list says. Maybe the list is old, so get the entry again."""
        try:
            connection.keep_skill(await skills.one(connection.client, uri))
        except Exception:  # the list stays as it is, and the model was told that the skill was not loaded
            return
