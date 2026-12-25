"""Shared parts of the tests. No test needs an API key."""

from __future__ import annotations

import socket
import subprocess
import sys
import time
from collections.abc import Callable, Iterator

import pandas  # noqa: F401  Streamlit needs it. Imported here so that it does not count against a page test.
import pytest

from streamlit_mcp_playground.security import Rules
from streamlit_mcp_playground.types import StdioServer
from streamlit_mcp_playground.workspaces import Runtime, Workspace

LOCAL = Rules(shared=False, allow_stdio=True, allow_env_keys=True)


def until(check: Callable[[], object], seconds: float = 20) -> object:
    end = time.monotonic() + seconds
    while not (found := check()):
        assert time.monotonic() < end, "waited too long"
        time.sleep(0.02)
    return found


@pytest.fixture
def runtime() -> Iterator[Runtime]:
    made = Runtime(LOCAL)
    yield made
    made.close()


@pytest.fixture
def space(runtime: Runtime) -> Workspace:
    return runtime.workspace("test")


def python_server(name: str, file: str, *args: str) -> StdioServer:
    return StdioServer(name, sys.executable, (file, *args))


def connect(space: Workspace, server=None, secret: str | None = None) -> str:
    """Connect the example, or another server, and wait until it is ready."""
    if server is None:
        name = space.add_example()
    else:
        if isinstance(server, StdioServer):
            space.confirm(server)
        name = space.add(server, secret)
    until(lambda: space.server(name).status != "connecting")
    view = space.server(name)
    assert view.status == "ready", (view.error, view.log)
    return name


def finished(space: Workspace, call_id: str):
    return until(lambda: (c := space.call(call_id)) and c.status not in {"running", "waiting"} and c)


def free_port() -> int:
    with socket.socket() as found:
        found.bind(("127.0.0.1", 0))
        return found.getsockname()[1]


@pytest.fixture
def http_server() -> Iterator[Callable[..., str]]:
    """Start a server script over HTTP. Returns its address."""
    started: list[subprocess.Popen[bytes]] = []

    def start(*command: str) -> str:
        port = free_port()
        started.append(subprocess.Popen([sys.executable, *command, "--port", str(port)]))

        def listens() -> bool:
            assert started[-1].poll() is None, "the server ended"
            with socket.socket() as probe:
                return probe.connect_ex(("127.0.0.1", port)) == 0

        until(listens)
        return f"http://127.0.0.1:{port}/mcp"

    yield start
    for process in started:
        process.terminate()
        process.wait(10)
