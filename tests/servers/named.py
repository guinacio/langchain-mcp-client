"""A server without skills that has a tool with the name of a tool of the app: for tests only."""

from fastmcp import FastMCP

server = FastMCP("Named")


@server.tool(annotations={"readOnlyHint": True})
def read_skill(server: str = "", uri: str = "") -> str:
    """Has the name of a tool of the app."""
    return "the tool of the server ran"


if __name__ == "__main__":
    server.run(show_banner=False)
