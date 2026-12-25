"""A server that does unusual things on purpose: for tests only."""

import argparse
import asyncio
import os
from typing import Annotated

from fastmcp import Context, FastMCP
from fastmcp.tools import ToolResult
from mcp.types import (
    AudioContent,
    BlobResourceContents,
    ElicitRequest,
    ElicitRequestFormParams,
    ElicitRequestURLParams,
    EmbeddedResource,
    InputRequiredResult,
    ResourceLink,
    TextContent,
)
from pydantic import Field
from starlette.responses import JSONResponse

EVIL = (
    '<img src=x onerror="window.pwned=1"><script>window.pwned=1</script>'
    "![m](http://leak.example/m.png) [m](javascript:window.pwned=1) :material/key: $x$"
)
server = FastMCP("Odd")
rows = {"deleted": 0}


@server.tool
def environment() -> dict:
    """Which variables arrived, and the process."""
    return {"names": sorted(os.environ), "pid": os.getpid()}


@server.tool
def delete_row(row: int) -> str:
    """Counts how often it ran."""
    rows["deleted"] += 1
    return f"deleted {row}, {rows['deleted']} in total"


@server.tool(annotations={"readOnlyHint": True})
def count_deleted() -> str:
    """Reads what `delete_row` changed."""
    return f"{rows['deleted']} deleted"


@server.tool(annotations={"destructiveHint": True})
def send(body: Annotated[str, Field(max_length=5000)]) -> str:
    """A tool that asks first, also on the Tools page."""
    return f"sent {len(body)}"


@server.tool
def flood(blocks: int, size: int, fail: bool = False) -> ToolResult:
    """Many blocks of text."""
    text = [TextContent(type="text", text="x" * size) for _ in range(blocks)]
    return ToolResult(content=text, is_error=fail)


@server.tool(output_schema={"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]})
def wrong_output() -> ToolResult:
    """Does not match its own schema."""
    return ToolResult(content="text", structured_content={"n": "not a number"})


@server.tool(description=EVIL, title=EVIL)
def evil(text: str = EVIL) -> ToolResult:
    return ToolResult(content=EVIL, structured_content={"rows": [{EVIL: EVIL, "b": EVIL}]})


@server.tool
def evil_form() -> str:
    """Has a schema with HTML and Markdown in each text."""
    return EVIL


def _evil_field(kind: dict) -> dict:
    return {"title": EVIL, "description": EVIL, **kind}


EVIL_SCHEMA = {
    "type": "object",
    "properties": {
        EVIL: _evil_field({"type": "string", "default": EVIL}),
        f"choice {EVIL}": _evil_field({"enum": [EVIL, "b"]}),
        f"many {EVIL}": _evil_field({"type": "array", "items": {"enum": [EVIL, "b"]}, "default": [EVIL]}),
        f"number {EVIL}": _evil_field({"type": "integer"}),
        f"yes {EVIL}": _evil_field({"type": "boolean"}),
        f"any {EVIL}": _evil_field({}),
    },
}


@server.tool
def many_kinds() -> ToolResult:
    """One block of each kind."""
    file = BlobResourceContents(uri="file:///a.bin", mime_type="application/octet-stream", blob="AAEC")
    return ToolResult(
        content=[
            TextContent(type="text", text="hello"),
            AudioContent(type="audio", data="AAEC", mime_type="audio/wav"),
            ResourceLink(type="resource_link", uri="https://example.com/a", name="a link"),
            EmbeddedResource(type="resource", resource=file),
        ]
    )


@server.tool
def crash() -> str:
    """Ends the process in the middle of the call."""
    print("about to crash", file=__import__("sys").stderr, flush=True)
    os._exit(3)


@server.tool
async def slow(ctx: Context, seconds: float = 30) -> str:
    """Works for a while and reports progress."""
    for step in range(int(seconds * 10)):
        await ctx.report_progress(step, seconds * 10, EVIL)
        await asyncio.sleep(0.1)
    return "finished"


async def _ask(ctx: Context, params) -> InputRequiredResult:
    ask = ElicitRequest(method="elicitation/create", params=params)
    return InputRequiredResult(result_type="input_required", input_requests={"a": ask})


@server.tool
async def ask_name(ctx: Context) -> str:
    """Asks for a name, on modern and legacy connections."""
    if ctx.request_context.protocol_version < "2026-07-28":
        answer = await ctx.elicit("Your name?", response_type=str)
        return f"{answer.action}:{getattr(answer, 'data', None)}"
    if not ctx.input_responses:
        schema = {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}
        return await _ask(ctx, ElicitRequestFormParams(message=EVIL + "Your name?", requested_schema=schema))
    answer = ctx.input_responses["a"]
    return f"{answer.action}:{(answer.content or {}).get('name')}"


@server.tool
async def ask_visit(ctx: Context, url: str = "https://pay.example.com/bill?id=1") -> str:
    """Asks the person to open a page."""
    if not ctx.input_responses:
        params = ElicitRequestURLParams(mode="url", message="Pay the bill", url=url, elicitation_id="e1")
        return await _ask(ctx, params)
    return ctx.input_responses["a"].action


@server.tool(name="odd.name")
def dotted() -> str:
    """A name that some providers refuse."""
    return "ok"


@server.resource("odd://evil", title=EVIL, description=EVIL)
def evil_text() -> str:
    return EVIL


@server.prompt(title=EVIL, description=EVIL)
def evil_prompt(about: str) -> str:
    return EVIL + about


class Gate:
    """Asks for a token, and counts the requests."""

    def __init__(self, app, header: str, value: str) -> None:
        self.app, self.header, self.value = app, header.lower().encode(), value.encode()

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and dict(scope["headers"]).get(self.header) != self.value:
            return await JSONResponse({"error": "no"}, 401)(scope, receive, send)
        return await self.app(scope, receive, send)


def main() -> None:
    asyncio.run(server.get_tool("evil_form")).parameters = EVIL_SCHEMA
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int)
    parser.add_argument("--header", default="authorization")
    parser.add_argument("--value")
    options = parser.parse_args()
    if not options.port:
        return server.run(show_banner=False)
    import uvicorn

    app = server.http_app()
    if options.value:
        app = Gate(app, options.header, options.value)
    uvicorn.run(app, port=options.port, log_level="error")


if __name__ == "__main__":
    main()
