"""A list of servers as a file, in the `mcpServers` form that other MCP clients use. It never contains a secret."""

from __future__ import annotations

import json
from typing import Any

from .security import Refused
from .types import HttpServer, Server, StdioServer

MOST = 30


def dump(servers: list[Server]) -> str:
    entries: dict[str, Any] = {}
    for server in servers:
        if isinstance(server, StdioServer):
            entry: dict[str, Any] = {"command": server.command, "args": list(server.args)}
            if server.env_names:
                entry["env"] = {name: f"${{{name}}}" for name in server.env_names}
            if server.cwd:
                entry["cwd"] = server.cwd
        else:
            entry = {"type": "http", "url": server.url, "auth": server.auth}
            if server.header_name:
                entry["headerName"] = server.header_name
            if server.client_id:
                entry["clientId"] = server.client_id
        entries[server.name] = entry
    return json.dumps({"mcpServers": entries}, indent=2, ensure_ascii=False) + "\n"


def load(text: str) -> tuple[list[Server], list[str]]:
    """The servers in the file, and a note for each thing that was left out."""
    try:
        entries = json.loads(text)["mcpServers"]
        assert isinstance(entries, dict)  # noqa: S101
    except (ValueError, KeyError, TypeError, AssertionError, RecursionError) as error:
        raise Refused('This file has no "mcpServers" list.') from error
    servers: list[Server] = []
    notes: list[str] = []
    if len(entries) > MOST:
        notes.append(f"Only the first {MOST} servers were read.")
    for name, entry in list(entries.items())[:MOST]:
        try:
            server, note = _one(str(name)[:60], entry)
        except (Refused, KeyError, TypeError, ValueError, AttributeError) as error:
            notes.append(f"{name}: left out. {error if isinstance(error, Refused) else 'It cannot be read.'}")
            continue
        servers.append(server)
        if note:
            notes.append(f"{name}: {note}")
    return servers, notes


def _text(value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError
    return value


def _one(name: str, entry: dict[str, Any]) -> tuple[Server, str]:
    note = ""
    if "command" in entry:
        env = entry.get("env") or {}
        if any(value != f"${{{key}}}" for key, value in env.items()):
            note = "values of variables were not imported. Set them where the app runs."
        given = entry.get("args") or []
        if not isinstance(given, list):
            raise Refused('"args" must be a list.')
        args = tuple(_text(arg) for arg in given)
        cwd = _text(entry["cwd"]) if entry.get("cwd") else None
        return StdioServer(name, _text(entry["command"]), args, tuple(map(str, env)), cwd), note
    if entry.get("type") == "sse" or entry.get("transport") == "sse":
        raise Refused("SSE is not supported.")
    auth = entry.get("auth", "none")
    if entry.get("headers"):
        auth, note = "bearer", "headers were not imported. Enter the token again."
    if auth not in {"none", "bearer", "header", "oauth"}:
        auth = "none"
    header, client = entry.get("headerName"), entry.get("clientId")
    return HttpServer(name, _text(entry["url"]), auth, header and _text(header), client and _text(client)), note
