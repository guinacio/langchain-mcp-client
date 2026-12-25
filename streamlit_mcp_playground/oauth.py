"""Sign in with OAuth, for a copy of the app that runs on the person's own computer.

FastMCP does the protocol: discovery, PKCE, state, tokens. This file changes three things. The app never opens a
browser by itself, it shows the full address and the person opens it. Every request follows the URL rules. The
tokens stay in the memory of one connection.
"""

from __future__ import annotations

import asyncio
import warnings
from collections.abc import Awaitable, Callable
from urllib.parse import urlsplit

from fastmcp.client.auth import OAuth
from key_value.aio.stores.memory import MemoryStore
from mcp.shared.auth import AuthorizationCodeResult

from .security import Home, Refused, Rules, check_url, client_factory, is_loopback_name
from .types import HttpServer

CALLBACK_PORT = 33418  # used only with a client ID, because that address must be registered in advance


def callback_address() -> str:
    return f"http://localhost:{CALLBACK_PORT}/callback"


def check_sign_in_url(url: str) -> str:
    """The person will open this address. It comes from a server, so it can be anything."""
    url = check_url(url)
    parts = urlsplit(url)
    if parts.scheme != "https" and not is_loopback_name(parts.hostname):
        raise Refused("The sign-in page does not use https, so it is not shown.")
    return url


class SignIn(OAuth):
    def __init__(self, server: HttpServer, rules: Rules, show: Callable[[str], Awaitable[None]], home: Home) -> None:
        if rules.shared:
            raise Refused("OAuth sign-in works only when the app runs on your own computer.")
        self._show = show
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # FastMCP warns that tokens in memory are lost later. That is the plan.
            super().__init__(
                server.url,
                client_name="MCP Playground",
                token_storage=MemoryStore(),
                httpx_client_factory=client_factory(rules, home=home),
                client_id=server.client_id or None,
                callback_port=CALLBACK_PORT if server.client_id else None,
                callback_timeout=600,
            )

    async def redirect_handler(self, authorization_url: str) -> None:
        self._page = check_sign_in_url(authorization_url)

    async def callback_handler(self) -> AuthorizationCodeResult:
        """Show the page only when the local callback listens. Some providers redirect back at once."""
        showing = asyncio.create_task(self._show_when_ready())
        try:
            return await super().callback_handler()
        finally:
            showing.cancel()

    async def _show_when_ready(self) -> None:
        while True:
            try:
                _, writer = await asyncio.open_connection("localhost", self.redirect_port)
            except OSError:
                await asyncio.sleep(0.05)
            else:
                writer.close()
                return await self._show(self._page)
