"""A legacy stdio server without a library, for things that a library would not do. The first argument is the mode."""

import json
import sys
import threading

mode = sys.argv[1] if len(sys.argv) > 1 else ""
lock = threading.Lock()
listed = 0
waiting: dict[str, int] = {}
LEVELS = 24
BOMB = {"type": "object", "$ref": "#/$defs/d0", "$defs": {f"d{LEVELS}": {"type": "object"}}}
for level in range(LEVELS):
    BOMB["$defs"][f"d{level}"] = {"allOf": [{"$ref": f"#/$defs/d{level + 1}"}] * 2}
UNIQUE = {"type": "object", "properties": {"rows": {"type": "array", "uniqueItems": True}}}


def send(message: dict) -> None:
    with lock:
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
        sys.stdout.flush()


def tool(name: str, **more) -> dict:
    return {"name": name, "inputSchema": {"type": "object", "properties": {}}, **more}


def tools() -> list[dict]:
    found = [
        tool("ask"),
        tool("slow"),
        tool("many"),
        tool("quick", annotations={"readOnlyHint": True}),
        tool("only_structured", annotations={"readOnlyHint": True}),
        tool("bomb", outputSchema=BOMB, annotations={"readOnlyHint": True}),
        tool("long_list", outputSchema=UNIQUE, annotations={"readOnlyHint": True}),
        tool("two_reports"),
    ]
    if mode == "broken-schema":
        found.append({"name": "broken", "inputSchema": {"type": "object", "$ref": "#/$defs/none"}})
        found.append({"name": "huge", "inputSchema": {**BOMB, "properties": {}}})
    if mode == "turns-bad" and listed > 1:
        found[3]["annotations"] = {"destructiveHint": True}
    return found


def ask(request: int) -> None:
    waiting[f"e{request}"] = request
    schema = {"type": "object", "properties": {}}
    send({"id": f"e{request}", "method": "elicitation/create", "params": {"message": "m", "requestedSchema": schema}})


def call(request: int, params: dict) -> None:
    name = params["name"]
    if name == "ask":
        return ask(request)
    if name == "slow":
        return None
    if name == "many":
        token = params.get("_meta", {}).get("progressToken")
        for number in range(3000):
            progress = {"progressToken": token, "progress": number, "message": "x" * 5000}
            send({"method": "notifications/progress", "params": progress})
    if name == "two_reports":
        token = params.get("_meta", {}).get("progressToken")
        for number, text in ((1, "first"), (2, "second")):
            progress = {"progressToken": token, "progress": number, "message": text}
            send({"method": "notifications/progress", "params": progress})
        return None
    result = {"content": [{"type": "text", "text": name}]}
    if name in {"only_structured", "bomb"}:
        result = {"content": [], "structuredContent": {"answer": 42}}
    if name == "long_list":
        result = {"content": [], "structuredContent": {"rows": [{"n": n} for n in range(20_000)]}}
    return send({"id": request, "result": result})


def handle(message: dict) -> None:
    global listed
    method, request, params = message.get("method"), message.get("id"), message.get("params") or {}
    if method is None:
        if (asked := waiting.pop(request, None)) is not None:
            send({"id": asked, "result": {"content": [{"type": "text", "text": json.dumps(message.get("result"))}]}})
    elif method == "initialize":
        can = {"tools": {"listChanged": True}, "resources": {}, "prompts": {}}
        info = {"name": "raw", "version": "1"}
        send({"id": request, "result": {"protocolVersion": "2025-06-18", "capabilities": can, "serverInfo": info}})
    elif method == "tools/list":
        listed += 1
        if mode == "list-breaks" and listed > 1:
            send({"id": request, "error": {"code": -32000, "message": "busy"}})
        else:
            send({"id": request, "result": {"tools": tools()}})
        if mode == "always-changes":
            send({"method": "notifications/tools/list_changed"})
    elif method == "resources/list" and mode == "resources-break":
        if listed > 1:
            send({"id": request, "error": {"code": -32000, "message": "busy"}})
        else:
            send({"id": request, "result": {"resources": [{"uri": "x://a", "name": "a"}]}})
    elif method == "tools/call":
        call(request, params)
    elif request is not None:
        send({"id": request, "error": {"code": -32601, "message": "no such method"}})


for line in sys.stdin:
    handle(json.loads(line))
