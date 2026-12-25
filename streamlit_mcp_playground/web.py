"""Rules for the web server around the pages.

Streamlit compares only the host name of a page that connects. So a page on another port of this computer, such as a
development server, could control the app. This checks the port too.
"""

from __future__ import annotations

from typing import Any
from urllib.parse import urlsplit

PORTS = {"http": ":80", "https": ":443", "ws": ":80", "wss": ":443"}
HEADERS = {
    # The first two rules: no other site may show this app in a frame, and no image loads from another computer.
    b"content-security-policy": b"frame-ancestors 'none'; img-src 'self' data: blob:; media-src 'self' data: blob:; "
    b"object-src 'none'; base-uri 'self'; form-action 'self'",
    b"x-frame-options": b"DENY",
    b"referrer-policy": b"no-referrer",
}


class SameOrigin:
    """Refuses a WebSocket, or a request that changes something, from a page that is not this app."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] not in {"http", "websocket"}:
            return await self.app(scope, receive, send)
        headers = dict(scope["headers"])
        origin, host = headers.get(b"origin"), headers.get(b"host", b"").decode("latin-1").lower()
        reads = scope["type"] == "http" and scope["method"] in {"GET", "HEAD", "OPTIONS"}
        if origin is not None and not reads and not _same(origin.decode("latin-1").lower(), host):
            if scope["type"] == "websocket":
                await receive()
                return await send({"type": "websocket.close", "code": 1008})
            await send({"type": "http.response.start", "status": 403, "headers": []})
            return await send({"type": "http.response.body", "body": b"Not allowed from another page."})

        async def with_headers(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                kept = [(k, v) for k, v in message.get("headers", []) if k.lower() not in HEADERS]
                message = {**message, "headers": [*kept, *HEADERS.items()]}
            await send(message)

        return await self.app(scope, receive, with_headers)


def _same(origin: str, host: str) -> bool:
    """A browser leaves out the usual port. A proxy can write it."""
    parts = urlsplit(origin)
    return bool(parts.netloc) and parts.netloc == host.removesuffix(PORTS.get(parts.scheme, "-"))
