"""A server that wants OAuth. The sign-in page says yes to everyone. For tests only."""

import argparse

import uvicorn
from fastmcp import FastMCP
from fastmcp.server.auth.auth import ClientRegistrationOptions
from fastmcp.server.auth.providers.in_memory import InMemoryOAuthProvider

parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int, required=True)
port = parser.parse_args().port
auth = InMemoryOAuthProvider(
    base_url=f"http://127.0.0.1:{port}", client_registration_options=ClientRegistrationOptions(enabled=True)
)
server = FastMCP("Private", auth=auth)


@server.tool
def secret_word() -> str:
    return "xyzzy"


uvicorn.run(server.http_app(), port=port, log_level="error")
