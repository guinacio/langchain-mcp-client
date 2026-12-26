"""A server that runs its tools as tasks, well and badly: for tests only. It speaks JSON-RPC by hand.

Each tool is one case. The tool `seen` returns every request about a task that came in. The first argument is the mode:
"undeclared" sends tasks without the extension, and "legacy" speaks an old protocol and sends them too.
"""

import json
import os
import sys
import threading

mode = sys.argv[1] if len(sys.argv) > 1 else ""
lock = threading.Lock()
seen: list[dict] = []
stopped: set[int] = set()  # requests that the client no longer wants
tasks: dict[str, dict] = {}
TASKS = "io.modelcontextprotocol/tasks"
TEXT = {"content": [{"type": "text", "text": "the result"}]}
FORM = {"type": "object", "properties": {"name": {"type": "string"}}}


def question(text: str) -> dict:
    return {"method": "elicitation/create", "params": {"mode": "form", "message": text, "requestedSchema": FORM}}


def working(_: dict) -> dict:
    return {"status": "working", "statusMessage": "still at it"}


def completed(result: object) -> dict:
    return {"status": "completed", "result": result}


def ends(task: dict) -> dict:
    return completed(TEXT) if task["looks"] > 2 else {"status": "working", "statusMessage": f"look {task['looks']}"}


def asks(task: dict) -> dict:
    if task["answers"]:
        return completed({"content": [{"type": "text", "text": json.dumps(task["answers"])}]})
    return {"status": "input_required", "inputRequests": {"a": question("Your name?")}}


def asks_two(task: dict) -> dict:
    both = {"a": question("First?"), "b": question("Second?")}
    return asks(task) if task["answers"] else {"status": "input_required", "inputRequests": both}


def slow_ack(task: dict) -> dict:
    task["later"] = task.get("later", 0) + bool(task["answers"])
    return asks(task if task["later"] > 3 else {"answers": {}})


def takes_back(task: dict) -> dict:
    return asks({"answers": {}}) if task["looks"] < 12 else ends(task)


def new_question_each_time(task: dict) -> dict:
    return {"status": "input_required", "inputRequests": {f"k{task['looks']}": question("Again?")}}


def hiccup(task: dict) -> dict:
    return (
        {"error": "busy"} if task["looks"] in {1, 2, 4, 5} else completed(TEXT) if task["looks"] > 5 else working(task)
    )


HIDDEN = "<b onclick=x>loud</b> \u202e\n" + "x" * 1_000_000
CASES = {
    "ends": ends,
    "ended_at_once": lambda _: completed(TEXT),
    "tool_error": lambda _: completed({"content": [{"type": "text", "text": "no such shelf"}], "isError": True}),
    "fails": lambda _: {"status": "failed", "error": {"code": -32603, "message": "it broke\u202e"}},
    "fails_oddly": lambda _: {"status": "failed", "error": ["x"], "statusMessage": "out of paper"},
    "server_cancels": lambda _: {"status": "cancelled", "statusMessage": "closing time"},
    "never": working,
    "stubborn": working,
    "late": working,
    "quits_late": working,
    "asks": asks,
    "asks_two": asks_two,
    "slow_ack": slow_ack,
    "takes_back": takes_back,
    "new_question_each_time": new_question_each_time,
    "wants_a_model": lambda _: {
        "status": "input_required",
        "inputRequests": {"s": {"method": "sampling/createMessage", "params": {"messages": [], "maxTokens": 5}}},
    },
    "opens_a_file": lambda _: {
        "status": "input_required",
        "inputRequests": {
            "u": {
                "method": "elicitation/create",
                "params": {"mode": "url", "message": "x", "url": "file:///etc/passwd", "elicitationId": "1"},
            }
        },
    },
    "odd_questions": lambda t: {"status": "input_required", "inputRequests": ["x"]} if t["looks"] < 3 else ends(t),
    "other_id": lambda _: {"status": "completed", "result": TEXT, "taskId": "of-somebody-else"},
    "odd_status": lambda _: {"status": ["working"]},
    "loud": lambda _: {"status": "working", "statusMessage": HIDDEN},
    "wild_times": lambda _: {"status": "working", "ttlMs": 10**400, "pollIntervalMs": -5},
    "zero_times": lambda _: {"status": "working", "ttlMs": 0, "pollIntervalMs": 0},
    "far_apart": lambda _: {"status": "working", "pollIntervalMs": 10**15},
    "short_life": lambda _: {"status": "working", "ttlMs": 400},
    "no_result": lambda _: {"status": "completed"},
    "bad_result": lambda _: completed({"content": 5}),
    "task_in_task": lambda _: completed({"resultType": "task", "taskId": "x", "status": "working", **TEXT}),
    "forgotten": lambda _: {"error": "no such task", "code": -32602},
    "says_the_id": lambda t: {
        "status": "failed",
        "statusMessage": f"{t['id']} is over",
        "error": {"code": -32603, "message": f"Task {t['id']} broke"},
    },
    "forgets_and_says_the_id": lambda t: {"error": f"Task {t['id']} not found\u202e", "code": -32602},
    "outage": lambda t: {"error": "busy"} if t["looks"] in range(2, 7) else completed(TEXT) if t["looks"] > 6 else {},
    "created_again": lambda t: {**working(t), "resultType": "task"},
    "many_questions": lambda _: {**working(_), "inputRequests": {str(n): question("?") for n in range(1000)}},
    "slow_to_stop": lambda _: {**working(_), "pollIntervalMs": 5000},
    "broken": lambda _: {"error": "busy"},
    "hiccup": hiccup,
    "silent": lambda _: {},
}
FIRST = {  # what the answer to tools/call has instead of the usual fields
    "ended_at_once": {"status": "completed"},
    "no_id": {"taskId": None},
    "long_id": {"taskId": "x" * 5000},
}
PLAIN = ("dies", "quick_and_plain", "writes", "seen", "plain", "slow_and_plain", "asks_before", "asks_before_task")


def send(message: dict) -> None:
    with lock:
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
        sys.stdout.flush()


def answer(request: int, result: dict) -> None:
    send({"id": request, "result": {"resultType": "complete", **result}})


def fail(request: int, text: str, code: int = -32000) -> None:
    send({"id": request, "error": {"code": code, "message": text}})


def create(request: int, name: str) -> None:
    task_id = f"{name}-{len(tasks) + 1}"
    tasks[task_id] = {"case": name, "looks": 0, "answers": {}, "cancelled": False, "id": task_id}
    times = {"createdAt": "2026-07-28T10:00:00Z", "lastUpdatedAt": "2026-07-28T10:00:00Z"}
    task = {"taskId": task_id, "status": "working", "ttlMs": 60_000, "pollIntervalMs": 50, **times}
    answer(request, {**task, "resultType": "task", **FIRST.get(name, {})})


def finish(request: int, name: str) -> None:
    if request not in stopped:
        seen.append({"method": "finished", "name": name})
        answer(request, TEXT)


def call(request: int, params: dict) -> None:
    name = params["name"]
    if name == "seen":
        return answer(request, {**TEXT, "structuredContent": {"seen": seen}})
    if name == "plain":
        return answer(request, TEXT)
    if name == "dies":
        os._exit(1)
    if name in {"quick_and_plain", "writes"}:
        return threading.Timer(0.3 if name == "quick_and_plain" else 2, finish, (request, name)).start()
    if name == "slow_and_plain":
        return None
    if name in {"asks_before", "asks_before_task"}:
        if not params.get("inputResponses"):
            return answer(request, {"resultType": "input_required", "inputRequests": {"a": question("Before?")}})
        seen.append({"method": "tools/call", "inputResponses": params["inputResponses"]})
        return answer(request, TEXT) if name == "asks_before" else create(request, "never")
    if name in {"late", "quits_late"}:
        return threading.Timer(0.6, create, (request, name)).start()
    return create(request, name)


def look(request: int, task_id: str) -> None:
    task = tasks[task_id]
    task["looks"] += 1
    task["after"] = task.get("after", 0) + task["cancelled"]
    if task["cancelled"] and task["case"] != "stubborn" and (task["case"] != "slow_to_stop" or task["after"] > 1):
        said = completed(TEXT) if task["case"] == "quits_late" else {"status": "cancelled"}
    else:
        said = CASES[task["case"]](task)
    if "error" in said and "status" not in said:
        return fail(request, said["error"], said.get("code", -32000))
    if not said:
        return None
    return answer(request, {"taskId": task_id, "ttlMs": 60_000, "pollIntervalMs": 50, **said})


def handle(message: dict) -> None:
    method, request, params = message.get("method", ""), message.get("id"), message.get("params") or {}
    can = {"tools": {}} | ({} if mode == "undeclared" else {"extensions": {TASKS: {}}})
    info = {"name": "tasks", "version": "1"}
    if method.startswith("tasks/"):
        entry = {"method": method, "taskId": params.get("taskId")}
        seen.append(entry | ({"inputResponses": params["inputResponses"]} if "inputResponses" in params else {}))
        print(method, params.get("taskId"), file=sys.stderr, flush=True)
    if method == "notifications/cancelled":
        stopped.add(params.get("requestId"))
        seen.append({"method": method, "requestId": params.get("requestId")})
    if request is None:
        return
    if method == "server/discover" and mode != "legacy":
        versions = {"supportedVersions": ["2026-07-28"], "ttlMs": 0, "cacheScope": "private"}
        answer(request, {**versions, "capabilities": can, "serverInfo": info})
    elif method == "initialize" and mode == "legacy":
        send(
            {"id": request, "result": {"protocolVersion": "2025-06-18", "capabilities": can, "serverInfo": info}},
        )
    elif method == "tools/list":
        names = sorted({*CASES, *FIRST, *PLAIN})
        listed = [{"name": name, "inputSchema": {"type": "object", "properties": {}}} for name in names]
        answer(request, {"tools": listed, "ttlMs": 0, "cacheScope": "private"})
    elif method == "tools/call":
        call(request, params)
    elif method == "tasks/get" and params["taskId"] in tasks:
        look(request, params["taskId"])
    elif method == "tasks/update":
        tasks[params["taskId"]]["answers"] |= params["inputResponses"]
        answer(request, {})
    elif method == "tasks/cancel":
        tasks[params["taskId"]]["cancelled"] = True
        answer(request, {})
    else:
        fail(request, "no such method", -32601)


for line in sys.stdin:
    handle(json.loads(line))
