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
from mcp import MCPError
from pydantic import BaseModel, Field

from . import skills
from .connections import Connection
from .security import Refused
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

    def forget(self, server: str, removed: bool = False) -> None:
        """The connection ended. What was allowed was for that connection. A later one must ask again.

        A skill that the person switched off stays off until the server leaves the list.
        """
        for table in (self.allowed, self.held):
            for key in [key for key in table if key[0] == server]:
                table.pop(key)
        if removed:
            self.off = {key for key in self.off if key[0] != server}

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
            for name, connection in list(connections().items())  # a page reads this while the loop changes it
            if connection.view.status == "ready"
            for info in connection.view.skills
            if shelf.usable(name, info)
        ]

    @property
    def told(self) -> list[tuple[str, SkillInfo]]:
        """The skills that are in the list for the model. Fewer than `offered` when there are very many."""
        return skills.told(self.offered)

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
            if not self._still(connection, server, info):
                raise Refused("The server changed this skill in the meantime, so it was not loaded. Try it again.")
            self._shelf.allowed[(server, uri)] = skills.key(info)
        main = skills.resolve(info, info.uri)
        if main is None:
            raise Refused("The server does not list the SKILL.md of this skill, so it cannot be loaded.")
        try:
            body = await self._read(connection, info, main)
        except skills.Changed as error:
            await self._again(connection, uri)
            raise Refused(f"{error} The skill was not loaded. Call read_skill again to get the new one.") from None
        # The read took time. The person can have switched the skill off, or the server can be gone.
        if not self._still(connection, server, info) or self._shelf.allowed.get((server, uri)) != skills.key(info):
            raise Refused("This skill was switched off or changed in the meantime, so it was not loaded.")
        self._shelf.held[(server, uri)] = info
        return skills.loaded_text(server, info, skills.shown(body) or "(SKILL.md is not text.)")

    async def _file(self, server: str, uri: str, path: str) -> str:
        connection = self._connection(server)
        info = self._shelf.held.get((server, uri))
        allowed = info is not None and self._shelf.allowed.get((server, uri)) == skills.key(info)
        # The server must still list the skill. Else the person has no place to see it or to switch it off.
        if info is None or not allowed or self._listed(connection, server, uri) is None:
            self._shelf.held.pop((server, uri), None)
            raise Refused("This skill is not loaded. Load it with read_skill first.")
        file = skills.resolve(info, path)
        if file is None:
            names = ", ".join(skills.named(f.path) for f in info.files[:100])
            raise Refused(f"The skill has no file with this path. Its files: {names}")
        try:
            content = await self._read(connection, info, file)
        except skills.Changed as error:
            self._shelf.held.pop((server, uri), None)
            await self._again(connection, uri)
            raise Refused(f"{error} The skill changed on the server. Call read_skill again.") from None
        if self._shelf.held.get((server, uri)) is not info or self._listed(connection, server, uri) is None:
            raise Refused("This skill was switched off or changed in the meantime. Load it with read_skill again.")
        return skills.file_text(server, info, file, content)

    @staticmethod
    async def _read(connection: Connection, info: SkillInfo, file: Any) -> bytes:
        """Read and check one file. An error text of the server is not part of the skill. The model does not get it."""
        try:
            return await skills.read(connection.client, info, file)
        except (Refused, asyncio.CancelledError):
            raise
        except MCPError:
            raise Refused("The server answered with an error, so the file was not read.") from None
        except Exception:
            raise Refused("The server did not answer, so the file was not read.") from None

    def _still(self, connection: Connection, server: str, info: SkillInfo) -> bool:
        """The connection is the same and it still has this skill, with the same content."""
        now = self._listed(connection, server, info.uri)
        same = now is not None and skills.key(now) == skills.key(info)
        return same and self._connections().get(server) is connection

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
