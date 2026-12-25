"""A server on an old protocol version that says it has skills: for tests only. It speaks JSON-RPC by hand."""

import json
import sys


def send(message: dict) -> None:
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
    sys.stdout.flush()


for line in sys.stdin:
    got = json.loads(line)
    method, number = got.get("method"), got.get("id")
    if method == "initialize":
        can = {"tools": {}, "resources": {}, "extensions": {"io.modelcontextprotocol/skills": {}}}
        info = {"name": "old", "version": "1"}
        send({"id": number, "result": {"protocolVersion": "2025-06-18", "capabilities": can, "serverInfo": info}})
    elif method == "tools/list":
        send({"id": number, "result": {"tools": []}})
    elif method == "resources/list":
        send({"id": number, "result": {"resources": []}})
    elif method == "resources/templates/list":
        send({"id": number, "result": {"resourceTemplates": []}})
    elif method == "skills/list":
        print("skills/list was asked for", file=sys.stderr, flush=True)
        send({"id": number, "result": {"skills": []}})
    elif number is not None:
        send({"id": number, "error": {"code": -32601, "message": "no such method"}})
