"""The rules for commands, URLs, secrets and approval. See docs/v2/plan.md, section 8.

Pages explain these rules to the person. This module enforces them, so a mistake in a page cannot skip one.
"""

from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import json
import os
import re
import shlex
import socket
import sys
import unicodedata
from collections.abc import AsyncGenerator, Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

import httpx2
from mcp.os.win32.utilities import get_windows_executable_command

from .types import HttpServer, Policy, StdioServer, ToolInfo, ToolKind

IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address


class Refused(Exception):
    """A rule does not allow this. The text is written for the person who uses the app."""


# Who can reach the app ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Rules:
    """What this copy of the app may do. A shared copy is one that other computers can reach."""

    shared: bool = True
    allow_stdio: bool = False
    allow_env_keys: bool = False
    allow_private: bool = False

    @classmethod
    def read(cls, address: str | None, hosts: Iterable[str], env: Mapping[str, str] = os.environ) -> Rules:
        """Local means: listens on loopback, and answers only to loopback names."""
        hosts = list(hosts)
        shared = not (is_loopback_name(address) and hosts and all(is_loopback_name(h) for h in hosts))
        return cls(
            shared=shared,
            allow_stdio=not shared or _on(env, "MCP_PLAYGROUND_ALLOW_STDIO"),
            allow_env_keys=not shared or _on(env, "MCP_PLAYGROUND_ALLOW_ENV_KEYS"),
            allow_private=_on(env, "MCP_PLAYGROUND_ALLOW_PRIVATE_URLS"),
        )


def _on(env: Mapping[str, str], name: str) -> bool:
    return env.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def is_loopback_name(name: str | None) -> bool:
    name = (name or "").strip().strip("[]").lower()
    if name == "localhost":
        return True
    try:
        return ipaddress.ip_address(name).is_loopback
    except ValueError:
        return False


# Commands -----------------------------------------------------------------------------------------------------


def split_args(text: str, windows: bool = sys.platform == "win32") -> tuple[str, ...]:
    """Split a line of arguments. No shell runs, so $NAME, * and | have no meaning."""
    try:
        if not windows:
            return tuple(shlex.split(text))
        lexer = shlex.shlex(text, posix=True, punctuation_chars=False)
        lexer.whitespace_split, lexer.escape, lexer.commenters = True, "", ""  # a backslash is part of a path
        return tuple(lexer)
    except ValueError as error:
        raise Refused("The arguments have a quote that is not closed.") from error


def join_args(args: Iterable[str], windows: bool = sys.platform == "win32") -> str:
    """The reverse of `split_args`."""
    if not windows:
        return shlex.join(args)

    def one(arg: str) -> str:
        if arg and not re.search(r"[\s'\"]", arg):
            return arg
        return "'\"'".join(f'"{part}"' for part in arg.split('"'))  # a double quote stands in single quotes

    return " ".join(map(one, args))


def command_line(server: StdioServer) -> str:
    """The exact command, with quotes where an argument has spaces or special characters."""
    return shlex.join([server.command, *server.args])


def fingerprint(server: StdioServer) -> str:
    """Changes when the command, an argument, the folder or a variable name changes."""
    parts = [server.command, list(server.args), sorted(server.env_names), server.cwd]
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def check_batch(server: StdioServer) -> None:
    """Windows runs .cmd and .bat files, such as npx, through cmd.exe, and that reads some characters as commands.

    Quotes do not reliably stop it, so such an argument is refused. The file is found as the MCP library finds it.
    """
    target = get_windows_executable_command(server.command)
    if not target.rstrip(" .").lower().endswith((".cmd", ".bat")):  # Windows ignores dots and spaces at the end
        return
    for part in (target, *server.args):
        if found := sorted(set(re.findall(r'[&|<>^%"!\r\n]', part))):
            names = " ".join("line break" if c in "\r\n" else c for c in found)
            raise Refused(
                f"On Windows, {server.command} starts through cmd.exe, which can read a part of an argument as another "
                f"command. This one has characters that are not allowed there ({names}): {part[:80]!r}. "
                "Leave them out, or start the program itself, for example node with the path of its script."
            )


def check_command(
    server: StdioServer, rules: Rules, confirmed: set[str], windows: bool = sys.platform == "win32"
) -> None:
    if not rules.allow_stdio:
        raise Refused("Commands are off, because other computers can reach this app.")
    if not server.command.strip():
        raise Refused("Enter a command.")
    if any("\0" in part for part in (server.command, *server.args, server.cwd or "")):
        raise Refused("The command contains a character that is not allowed.")
    for name in server.env_names:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise Refused(f"{name!r} is not a variable name. Enter names only, not values.")
    if server.cwd and not os.path.isdir(server.cwd):
        raise Refused("That folder does not exist.")
    if windows:
        check_batch(server)
    if fingerprint(server) not in confirmed:
        raise Refused("This command has not been confirmed.")


def environment(server: StdioServer, env: Mapping[str, str] = os.environ) -> dict[str, str]:
    """Only the variables the person named. FastMCP adds a short list of basics, such as PATH."""
    missing = [name for name in server.env_names if name not in env]
    if missing:
        raise Refused(f"Not set where the app runs: {', '.join(missing)}. Set it and start the app again.")
    return {name: env[name] for name in server.env_names}


# URLs ---------------------------------------------------------------------------------------------------------

# Addresses where cloud providers answer with credentials. Most are link-local, these are not.
_METADATA = {
    ipaddress.ip_address(a)
    for a in ("100.100.100.200", "168.63.129.16", "192.0.0.192", "fd00:ec2::254", "fd20:ce::254")
}
# IPv6 ranges that carry an IPv4 address in the last 32 bits.
_CARRIERS = [ipaddress.ip_network(n) for n in ("64:ff9b::/96", "64:ff9b:1::/48", "::/96", "::ffff:0:0:0/96")]
MAX_BODY = 64 * 1024 * 1024  # of one answer that is not a stream of events


def check_url(url: str) -> str:
    """The parts of the rule that need no lookup. Returns the address with a plain ASCII name.

    A name with other letters can look like a well-known one, so a person must see its real form (xn--...).
    """
    url = url.strip()
    try:
        parts = urlsplit(url)
        host, _ = parts.hostname, parts.port
    except ValueError as error:
        raise Refused("This is not a valid address.") from error
    if parts.scheme not in {"http", "https"}:
        raise Refused("The address must start with https:// or http://.")
    if not host or re.search(r"[\s\\\x00-\x1f]", url):
        raise Refused("This is not a valid address.")
    if parts.username is not None or parts.password is not None:
        raise Refused("Do not put a user name or password in the address.")
    if "%" in host and ":" not in host:
        raise Refused("This is not a valid address.")
    if not host.isascii():
        try:
            real = httpx2.URL(f"http://{host}").raw_host.decode()
        except (httpx2.InvalidURL, UnicodeError) as error:
            raise Refused("This is not a valid address.") from error
        port = f":{parts.port}" if parts.port else ""
        url = parts._replace(netloc=f"{real}{port}").geturl()
    return url


def _inner(ip: IPAddress) -> IPAddress:
    """The IPv4 address inside an IPv6 one, for the forms that carry one."""
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped:
            return ip.ipv4_mapped
        if ip.sixtofour:
            return ip.sixtofour
        if ip.teredo:
            return ip.teredo[1]
        if any(ip in network for network in _CARRIERS) and int(ip) > 1:  # not :: and ::1
            return ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
    return ip


def check_address(address: str, scheme: str, rules: Rules, from_internet: bool = False) -> None:
    """`from_internet` means that a server on the internet named this address, for example for OAuth."""
    ip = _inner(ipaddress.ip_address(address))
    if ip.is_loopback:
        if from_internet:
            raise Refused("A server on the internet pointed to an address on this computer. That is not allowed.")
        if rules.shared:
            raise Refused("This address points to the computer that runs the app. A shared copy does not allow that.")
        return
    if ip.is_link_local or ip.is_multicast or ip.is_unspecified or ip in _METADATA:
        raise Refused("This address is never allowed. It is link-local, or a cloud provider uses it for credentials.")
    if not ip.is_global or ip.is_reserved or getattr(ip, "is_site_local", False):
        if not rules.allow_private:
            raise Refused(
                "This address is on a private network. "
                "The person who runs the app can allow that with MCP_PLAYGROUND_ALLOW_PRIVATE_URLS=1."
            )
        return
    if scheme != "https":
        raise Refused("Use https:// for a server on the internet.")


async def resolve(host: str, port: int) -> list[str]:
    try:
        found = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError) as error:
        raise httpx2.ConnectError(f"The name {host} was not found.") from error
    return list(dict.fromkeys(str(entry[4][0]) for entry in found))


class Home:
    """The address that a person entered, and whether it is on this computer. One for each connection.

    That is decided from the addresses that the first request connects to. A name that later changes between this
    computer and another place is refused, because then a server on the internet could reach this computer.
    """

    def __init__(self, url: str) -> None:
        self._host = httpx2.URL(url).host if url else None
        self._outside = False if self._host is None or is_loopback_name(self._host) else None

    def is_outside(self, host: str, addresses: list[str]) -> bool:
        """`addresses` are the ones that the request to `host` is about to use."""
        if host == self._host:
            outside = not all(_inner(ipaddress.ip_address(a)).is_loopback for a in addresses)
            if self._outside is None:
                self._outside = outside
            if self._outside != outside:
                raise Refused(
                    f"The name {host} changed between an address on this computer and one outside. That is not allowed."
                )
        return self._outside is not False  # before the first request to the server itself, nothing here is reachable


class BadAnswer(Refused, httpx2.StreamError):
    """An answer that the app does not read. The MCP library knows the second type, so only this request fails."""


class GuardedTransport(httpx2.AsyncBaseTransport):
    """Checks each request, then connects to the address that was checked.

    Every request goes through here, also redirects and OAuth discovery. The name is looked up once, so it
    cannot point to another address between the check and the connection. TLS still checks the original name.
    Proxy settings from the environment are not used, because a proxy would look the name up again.
    """

    def __init__(self, rules: Rules, on_status: Callable[[int], None] | None = None, home: Home | str = "") -> None:
        self._rules, self._on_status = rules, on_status
        self._home = home if isinstance(home, Home) else Home(home)
        # One pool for each origin. A shared pool could reuse a TLS connection that was checked for another name.
        self._pools: dict[tuple[str, str, int], httpx2.AsyncHTTPTransport] = {}

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        url = request.url
        check_url(str(url))
        port = url.port or (443 if url.scheme == "https" else 80)
        addresses = await resolve(url.host, port)
        from_internet = self._home.is_outside(url.host, addresses)
        for address in addresses:
            check_address(address, url.scheme, self._rules, from_internet)
        key = (url.scheme, url.host, port)
        pool = self._pools.setdefault(key, httpx2.AsyncHTTPTransport())
        # The size of an answer is counted before it is unpacked, so a packed one could be a thousand times larger.
        headers = httpx2.Headers(request.headers)
        headers["accept-encoding"] = "identity"
        failed: httpx2.ConnectError | httpx2.ConnectTimeout | None = None
        for address in addresses:
            pinned = httpx2.Request(
                request.method,
                url.copy_with(host=address.partition("%")[0]),
                headers=headers,
                stream=request.stream,
                extensions={**request.extensions, "sni_hostname": url.host},
            )
            try:
                response = await pool.handle_async_request(pinned)
            except (httpx2.ConnectError, httpx2.ConnectTimeout) as error:
                failed = error  # nothing was sent, so the next address is safe to try
                continue
            if self._on_status:
                self._on_status(response.status_code)
            if response.headers.get("content-encoding", "identity").lower() != "identity":
                response.stream = _Packed(response.stream)
            elif not response.headers.get("content-type", "").startswith("text/event-stream"):
                response.stream = _Limited(response.stream)
            return response
        raise failed or httpx2.ConnectError("The name has no address.")

    async def aclose(self) -> None:
        for pool in self._pools.values():
            await pool.aclose()


class _Limited(httpx2.AsyncByteStream):
    """Stops an answer that does not end. The app keeps answers in memory."""

    def __init__(self, stream: Any) -> None:
        self._stream = stream

    async def __aiter__(self):
        size = 0
        async for part in self._stream:
            size += len(part)
            if size > MAX_BODY:
                raise BadAnswer(f"The answer is larger than {MAX_BODY // 1024 // 1024} MB.")
            yield part

    async def aclose(self) -> None:
        await self._stream.aclose()


class _Packed(_Limited):
    """Fails when it is read. The library expects such errors there, and keeps the connection."""

    async def __aiter__(self):
        raise BadAnswer("The server sent a compressed answer. The app asked for an uncompressed one.")
        yield b""


def client_factory(rules: Rules, on_status: Callable[[int], None] | None = None, home: Home | str = ""):
    """What FastMCP calls to make its HTTP client, for the server and for OAuth."""

    start = home if isinstance(home, Home) else Home(home)

    def factory(headers=None, timeout=None, auth=None, **_: Any) -> httpx2.AsyncClient:
        return httpx2.AsyncClient(
            transport=GuardedTransport(rules, on_status, start),
            headers=headers,
            auth=auth,
            timeout=timeout or httpx2.Timeout(30.0, read=None),
            follow_redirects=False,
        )

    return factory


class TokenAuth(httpx2.Auth):
    """Adds the token of a server, and only to requests for the origin of that server."""

    def __init__(self, url: str, header: str, value: str) -> None:
        self._origin, self._header, self._value = _origin(httpx2.URL(url)), header, value

    async def async_auth_flow(self, request: httpx2.Request) -> AsyncGenerator[httpx2.Request, httpx2.Response]:
        if _origin(request.url) == self._origin:
            request.headers[self._header] = self._value
        yield request


def _origin(url: httpx2.URL) -> tuple[str, str, int]:
    return url.scheme, url.host, url.port or (443 if url.scheme == "https" else 80)


def token_auth(server: HttpServer, secret: str | None) -> TokenAuth | None:
    if server.auth not in {"bearer", "header"}:
        return None
    if not secret:
        raise Refused("Enter the token for this server.")
    if not secret.isascii() or not secret.isprintable():
        raise Refused("The token contains a character that cannot be sent.")
    header = "Authorization" if server.auth == "bearer" else (server.header_name or "").strip()
    if not re.fullmatch(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+", header):
        raise Refused("Enter the name of the header.")
    if header.lower() in {"host", "content-length", "transfer-encoding", "connection"} or header.lower().startswith(
        "mcp-"
    ):
        raise Refused("That header is set by the app itself.")
    return TokenAuth(server.url, header, f"Bearer {secret}" if server.auth == "bearer" else secret)


# Secrets ------------------------------------------------------------------------------------------------------


def redact(text: str, secrets: Iterable[str | None]) -> str:
    """Remove known secrets from a text before it is shown."""
    for secret in sorted({s for s in secrets if s and len(s) >= 4}, key=len, reverse=True):
        text = text.replace(secret, "(hidden)")
    return text


# Text that a person or a model reads ------------------------------------------------------------------------


# Characters without a shape that Unicode does not count as control or format characters.
_BLANK = {0x034F, 0x115F, 0x1160, 0x17B4, 0x17B5, 0x2800, 0x3164, 0xFFA0}


def visible(text: str, lines: bool = True) -> str:
    """Show characters that have no shape, or that turn the text around. They can hide what a person allows.

    `lines=False` is for text that must fit on one line: it also shows line breaks and tabs.
    """

    def one(c: str) -> str:
        if c == " " or (lines and c in "\n\t"):
            return c
        kind, number = unicodedata.category(c), ord(c)
        hidden = kind[0] == "C" or kind[0] == "Z" or number in _BLANK
        hidden = hidden or 0xFE00 <= number <= 0xFE0F or 0x180B <= number <= 0x180F or number >= 0xE0000
        return {"\n": "\\n", "\t": "\\t", "\r": "\\r"}.get(c, f"\\u{number:04x}") if hidden else c

    return "".join(map(one, text))


# Approval -----------------------------------------------------------------------------------------------------


def kind_of(tool: ToolInfo) -> ToolKind:
    """What the server says about the tool. The server can be wrong, or lie."""
    if tool.destructive and not tool.read_only:
        return "destroy"
    if tool.read_only and not tool.destructive:
        return "read"
    if tool.read_only is None and tool.destructive is None:
        return "unmarked"
    return "write"


def must_ask(tool: ToolInfo, policy: Policy, caller: str = "model") -> bool:
    """Whether a person must allow this call first."""
    if caller == "person":
        return kind_of(tool) == "destroy"
    if policy == "never":
        return False
    return policy != "unless_read_only" or kind_of(tool) != "read"
