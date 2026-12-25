"""The rules for commands, URLs, secrets and approval."""

import asyncio
import ssl

import httpx2
import pytest

from streamlit_mcp_playground import security
from streamlit_mcp_playground.oauth import check_sign_in_url
from streamlit_mcp_playground.security import Refused, Rules
from streamlit_mcp_playground.types import HttpServer, StdioServer, ToolInfo

LOCAL = Rules.read("localhost", ["localhost", "127.0.0.1"], {})
SHARED = Rules.read("0.0.0.0", ["localhost"], {})
PRIVATE = Rules(shared=False, allow_private=True)


def test_a_copy_is_local_only_when_address_and_names_are_loopback():
    assert LOCAL == Rules(shared=False, allow_stdio=True, allow_env_keys=True)
    assert SHARED == Rules(shared=True)
    assert Rules.read(None, ["localhost"], {}).shared
    assert Rules.read("", ["localhost"], {}).shared
    assert Rules.read("localhost", [], {}).shared  # any host name would be answered
    assert Rules.read("localhost", ["localhost", "mcp.example.com"], {}).shared  # behind a proxy
    on = {"MCP_PLAYGROUND_ALLOW_STDIO": "1", "MCP_PLAYGROUND_ALLOW_ENV_KEYS": "true"}
    assert Rules.read("0.0.0.0", ["*"], on) == Rules(True, True, True)
    assert not Rules.read("0.0.0.0", ["*"], {"MCP_PLAYGROUND_ALLOW_STDIO": "0"}).allow_stdio


# Commands


def test_a_command_must_be_confirmed_and_again_after_any_change():
    server = StdioServer("a", "uvx", ("x",), ("TOKEN",))
    with pytest.raises(Refused, match="not been confirmed"):
        security.check_command(server, LOCAL, set())
    confirmed = {security.fingerprint(server)}
    security.check_command(server, LOCAL, confirmed)
    security.check_command(StdioServer("other name", "uvx", ("x",), ("TOKEN",)), LOCAL, confirmed)
    for changed in (
        StdioServer("a", "uv", ("x",), ("TOKEN",)),
        StdioServer("a", "uvx", ("x", "y"), ("TOKEN",)),
        StdioServer("a", "uvx", ("x",), ("TOKEN", "OTHER")),
        StdioServer("a", "uvx", ("x",), ("TOKEN",), "."),
    ):
        with pytest.raises(Refused, match="not been confirmed"):
            security.check_command(changed, LOCAL, confirmed)


def test_commands_are_off_on_a_shared_copy():
    server = StdioServer("a", "uvx")
    with pytest.raises(Refused, match="Commands are off"):
        security.check_command(server, SHARED, {security.fingerprint(server)})


@pytest.mark.parametrize("name", ["A=B", "A B", "1A", "", "A;B"])
def test_variable_names_only(name):
    with pytest.raises(Refused, match="names only"):
        security.check_command(StdioServer("a", "uvx", env_names=(name,)), LOCAL, set())


def test_arguments_are_split_without_a_shell():
    assert security.split_args("a 'b c' $HOME ; rm *", windows=False) == ("a", "b c", "$HOME", ";", "rm", "*")
    assert security.split_args(r'--dir C:\Users\me "C:\My Files" #x', windows=True) == (
        "--dir",
        r"C:\Users\me",
        r"C:\My Files",
        "#x",
    )
    with pytest.raises(Refused):
        security.split_args("'open", windows=False)


def test_environment_has_only_named_variables():
    server = StdioServer("a", "x", env_names=("A",))
    assert security.environment(server, {"A": "1", "OPENAI_API_KEY": "sk"}) == {"A": "1"}
    with pytest.raises(Refused, match="Not set"):
        security.environment(server, {})


# URLs


@pytest.mark.parametrize(
    "url",
    ["ftp://a.b", "file:///etc/x", "https://", "https://u:p@a.b", "https://u@a.b", "a.b/mcp", "javascript:alert(1)",
     "https://a.b\\@c.d", "https://a .b", "https://a.b:99999/", "https://[::1"],
)  # fmt: skip
def test_urls_that_are_refused(url):
    with pytest.raises(Refused):
        security.check_url(url)


@pytest.mark.parametrize(
    "address",
    ["169.254.169.254", "169.254.1.1", "fe80::1", "fe80::1%eth0", "100.100.100.200", "168.63.129.16", "fd00:ec2::254",
     "0.0.0.0", "::", "224.0.0.1", "::ffff:169.254.169.254", "64:ff9b::a9fe:a9fe", "2002:a9fe:a9fe::1"],
)  # fmt: skip
def test_addresses_that_are_never_allowed(address):
    for rules in (LOCAL, SHARED, PRIVATE, Rules(True, True, True, True)):
        with pytest.raises(Refused, match="never allowed"):
            security.check_address(address, "https", rules)


@pytest.mark.parametrize("address", ["10.0.0.1", "192.168.1.1", "172.16.0.1", "100.64.0.1", "fc00::1", "240.0.0.1"])
def test_private_addresses_need_the_operator(address):
    for scheme in ("http", "https"):
        with pytest.raises(Refused, match="private network"):
            security.check_address(address, scheme, LOCAL)
        security.check_address(address, scheme, PRIVATE)


@pytest.mark.parametrize("address", ["127.0.0.1", "127.8.8.8", "::1", "::ffff:127.0.0.1"])
def test_loopback_only_on_a_local_copy(address):
    security.check_address(address, "http", LOCAL)
    with pytest.raises(Refused, match="shared copy"):
        security.check_address(address, "https", Rules(True, True, True, True))


def test_the_internet_needs_https():
    security.check_address("93.184.216.34", "https", LOCAL)
    with pytest.raises(Refused, match="https"):
        security.check_address("93.184.216.34", "http", LOCAL)


def send(url: str, rules: Rules = LOCAL, monkeypatch=None, names: dict | None = None, **kwargs):
    async def lookup(host, _port):
        return names[host]

    if names is not None:
        monkeypatch.setattr(security, "resolve", lookup)

    async def go():
        async with security.client_factory(rules)(**kwargs) as client:
            return await client.get(url)

    return asyncio.run(go())


def test_a_name_with_one_bad_address_is_refused(monkeypatch):
    with pytest.raises(Refused):
        send("https://two.example", monkeypatch=monkeypatch, names={"two.example": ["93.184.216.34", "10.0.0.1"]})


def test_numbers_that_mean_loopback_are_seen():
    with pytest.raises((Refused, httpx2.ConnectError)):
        send("http://0x7f000001:1/", SHARED)
    with pytest.raises((Refused, httpx2.ConnectError)):
        send("http://2130706433:1/", SHARED)


async def _tiny_server(handler, ssl_context=None):
    server = await asyncio.start_server(handler, "127.0.0.1", 0, ssl=ssl_context)
    return server, server.sockets[0].getsockname()[1]


def test_the_checked_address_is_used_and_the_name_is_kept(monkeypatch):
    """v1 looked the name up twice, so it could point to another address the second time."""
    lookups, requests = [], []

    async def lookup(host, _port):
        lookups.append(host)
        return ["127.0.0.1"] if len(lookups) == 1 else ["10.0.0.1"]

    monkeypatch.setattr(security, "resolve", lookup)

    async def handler(reader, writer):
        requests.append((await reader.readuntil(b"\r\n\r\n")).decode())
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok")
        await writer.drain()
        writer.close()

    async def go():
        server, port = await _tiny_server(handler)
        async with server, security.client_factory(LOCAL)() as client:
            assert (await client.get(f"http://rebind.example:{port}/mcp")).text == "ok"
            assert lookups == ["rebind.example"]
            assert f"host: rebind.example:{port}" in requests[0].lower()
            with pytest.raises(Refused):
                await client.get(f"http://rebind.example:{port}/mcp")

    asyncio.run(go())


def test_tls_checks_the_name_not_the_address(monkeypatch):
    seen = []

    async def lookup(_host, _port):
        return ["127.0.0.1"]

    monkeypatch.setattr(security, "resolve", lookup)

    async def go():
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.set_servername_callback(lambda _s, name, _c: seen.append(name))
        server, port = await _tiny_server(lambda _r, w: w.close(), context)
        async with server, security.client_factory(LOCAL)() as client:
            with pytest.raises(httpx2.ConnectError):
                await client.get(f"https://name.example:{port}/")

    asyncio.run(go())
    assert seen == ["name.example"]


def test_a_redirect_is_not_followed_by_itself():
    async def handler(reader, writer):
        await reader.readuntil(b"\r\n\r\n")
        writer.write(b"HTTP/1.1 302 Found\r\nLocation: http://169.254.169.254/\r\nContent-Length: 0\r\n\r\n")
        await writer.drain()
        writer.close()

    async def go():
        server, port = await _tiny_server(handler)
        async with server, security.client_factory(LOCAL)() as client:
            assert (await client.get(f"http://127.0.0.1:{port}/")).status_code == 302
            with pytest.raises(Refused):
                await client.get(f"http://127.0.0.1:{port}/", follow_redirects=True)

    asyncio.run(go())


# Tokens


def _header(auth: security.TokenAuth, url: str, name: str) -> str | None:
    async def go():
        request = httpx2.Request("GET", url)
        async for sent in auth.async_auth_flow(request):
            return sent.headers.get(name)

    return asyncio.run(go())


def test_a_token_goes_only_to_its_own_origin():
    auth = security.token_auth(HttpServer("a", "https://a.example/mcp", "header", "X-Key"), "secret")
    assert _header(auth, "https://a.example/other", "x-key") == "secret"
    assert _header(auth, "https://a.example:443/other", "x-key") == "secret"
    for other in ("https://b.example/mcp", "http://a.example/mcp", "https://a.example:8443/mcp"):
        assert _header(auth, other, "x-key") is None


@pytest.mark.parametrize("name", ["", "A B", "A:B", "A\r\nB", "Host", "Mcp-Session-Id", "Content-Length"])
def test_header_names_that_are_refused(name):
    with pytest.raises(Refused):
        security.token_auth(HttpServer("a", "https://a.example", "header", name), "secret")


@pytest.mark.parametrize("secret", ["", None, "a\r\nX: y", "\u00e9"])
def test_tokens_that_are_refused(secret):
    with pytest.raises(Refused):
        security.token_auth(HttpServer("a", "https://a.example", "bearer"), secret)


def test_redact():
    assert (
        security.redact("key sk-12345678 and sk-1234", ["sk-1234", "sk-12345678", "", None])
        == "key (hidden) and (hidden)"
    )


def test_sign_in_address_must_be_https_or_loopback():
    check_sign_in_url("https://login.example/authorize?x=1")
    check_sign_in_url("http://127.0.0.1:9000/authorize")
    for url in ("http://login.example/", "javascript:alert(1)", "data:text/html,x", "https://u:p@login.example/"):
        with pytest.raises(Refused):
            check_sign_in_url(url)


# Approval


@pytest.mark.parametrize(
    ("read_only", "destructive", "kind", "asks"),
    [
        (True, None, "read", False),
        (True, False, "read", False),
        (True, True, "write", True),  # it says both, so it is not trusted
        (None, None, "unmarked", True),
        (False, False, "write", True),
        (False, True, "destroy", True),
        (None, True, "destroy", True),
    ],
)
def test_approval(read_only, destructive, kind, asks):
    tool = ToolInfo("t", "T", "", {}, read_only=read_only, destructive=destructive)
    assert security.kind_of(tool) == kind
    assert security.must_ask(tool, "unless_read_only") is asks
    assert security.must_ask(tool, "always")
    assert not security.must_ask(tool, "never")
    assert security.must_ask(tool, "never", "person") is (kind == "destroy")
