"""Keys, building a model, and the model list. Real providers are not called."""

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx2
import pytest

from streamlit_mcp_playground import models, server_list
from streamlit_mcp_playground.security import Refused, Rules
from streamlit_mcp_playground.types import HttpServer, ModelChoice, StdioServer

LOCAL, SHARED = Rules(False, True, True), Rules()
ENV = {"OPENAI_API_KEY": "sk-env", "ANTHROPIC_API_KEY": "ak-env", "GOOGLE_API_KEY": "gk-env"}


def test_environment_keys_are_off_on_a_shared_copy(monkeypatch):
    for name, value in ENV.items():
        monkeypatch.setenv(name, value)
    for provider in ("openai", "anthropic", "google"):
        choice = ModelChoice(provider, "m")
        assert models.key_for(choice, LOCAL, ENV).endswith("-env")
        with pytest.raises(Refused, match="Enter a key"):
            models.build(choice, SHARED)
        assert models.key_source(provider, "typed-key", SHARED, ENV) == "typed"


@pytest.mark.parametrize("provider", ["openai", "anthropic", "google", "ollama"])
def test_models_can_be_built(provider):
    model = models.build(ModelChoice(provider, "some-model", key="typed-key"), LOCAL, {})
    assert "typed-key" not in repr(model)


def test_no_variable_replaces_a_typed_key(monkeypatch):
    """What goes out, on a shared copy where the operator has set each variable that the libraries read."""
    seen = []

    class Provider(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(str(self.headers))
            self.send_response(401)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    address = f"http://127.0.0.1:{server.server_port}"
    keys = ["OPENAI_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "GOOGLE_API_KEY", "GEMINI_API_KEY"]
    for name in [*keys, "LANGSMITH_API_KEY", "LANGSMITH_GATEWAY_API_KEY"]:
        monkeypatch.setenv(name, "operator-key")
    for name in ("OPENAI_BASE_URL", "ANTHROPIC_BASE_URL", "GOOGLE_GEMINI_BASE_URL", "GOOGLE_VERTEX_BASE_URL"):
        monkeypatch.setenv(name, address)
    monkeypatch.setenv("LANGSMITH_GATEWAY", address)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    try:
        for switch in ("NOTHING", "GOOGLE_GENAI_USE_VERTEXAI", "GOOGLE_GENAI_USE_ENTERPRISE"):
            monkeypatch.setenv(switch, "true")
            for provider in ("openai", "anthropic", "google"):
                seen.clear()
                with pytest.raises(Exception):  # noqa: B017  each library has its own
                    models.build(ModelChoice(provider, "m", key="typed-key"), SHARED).invoke("x")
                assert seen and all("typed-key" in h and "operator-key" not in h for h in seen), (switch, provider)
    finally:
        server.shutdown()
        server.server_close()


def test_custom_headers_cannot_replace_a_typed_key():
    for provider, header in (("openai", "Authorization: Bearer x"), ("anthropic", "a: b\nX-Api-Key: x")):
        env = {f"{provider.upper()}_CUSTOM_HEADERS": header, f"{provider.upper()}_API_KEY": "k"}
        with pytest.raises(Refused, match="would replace your key"):
            models.build(ModelChoice(provider, "m", key="typed-key"), SHARED, env)
        models.build(ModelChoice(provider, "m"), LOCAL, env)  # the operator's own key
        models.build(ModelChoice(provider, "m", key="typed-key"), SHARED, {next(iter(env)): "X-Team: a"})


def test_the_ollama_address_is_not_chosen_by_visitors():
    choice = ModelChoice("ollama", "m", base_url="http://10.0.0.5:11434")
    assert models.ollama_url(choice, LOCAL, {}) == "http://10.0.0.5:11434"
    assert models.ollama_url(choice, SHARED, {"OLLAMA_HOST": "ollama:11434"}) == "http://ollama:11434"


@pytest.mark.parametrize(
    ("provider", "body", "header"),
    [
        ("openai", {"data": [{"id": "b"}, {"id": "a"}]}, ("authorization", "Bearer k")),
        ("anthropic", {"data": [{"id": "b"}, {"id": "a"}]}, ("x-api-key", "k")),
        (
            "google",
            {
                "models": [
                    {"name": "models/b", "supportedGenerationMethods": ["generateContent"]},
                    {"name": "models/a", "supportedGenerationMethods": ["generateContent"]},
                    {"name": "models/embed", "supportedGenerationMethods": ["embedContent"]},
                ]
            },
            ("x-goog-api-key", "k"),
        ),
        ("ollama", {"models": [{"name": "b"}, {"name": "a"}]}, None),
    ],
)
def test_model_list(provider, body, header):
    def handler(request):
        assert "k" not in str(request.url.query)
        if header:
            assert request.headers[header[0]] == header[1]
        return httpx2.Response(200, json=body)

    found = models.list_models(ModelChoice(provider, key="k"), LOCAL, {}, httpx2.MockTransport(handler))
    assert found == ["a", "b"]


@pytest.mark.parametrize("answer", [httpx2.Response(401), httpx2.Response(500), httpx2.Response(200, text="<html>")])
def test_model_list_errors(answer):
    with pytest.raises(Refused, match="OpenAI"):
        models.list_models(ModelChoice("openai", key="k"), LOCAL, {}, httpx2.MockTransport(lambda _r: answer))


# The server list file


def test_server_list_round_trip():
    servers = [
        StdioServer("notes", "uvx", ("notes-server", "--x"), ("TOKEN",), "/tmp"),
        HttpServer("docs", "https://docs.example/mcp", "header", "X-Key"),
        HttpServer("mail", "https://mail.example/mcp", "oauth", None, "client"),
    ]
    assert server_list.load(server_list.dump(servers)) == (servers, [])


def test_server_list_from_another_client():
    text = """{"mcpServers": {
        "a": {"command": "npx", "args": ["-y", "x"], "env": {"TOKEN": "secret-value"}},
        "b": {"url": "https://b.example/mcp", "headers": {"Authorization": "Bearer secret-value"}},
        "c": {"type": "sse", "url": "https://c.example/sse"},
        "d": {"command": 5},
        "e": "text"}}"""
    servers, notes = server_list.load(text)
    assert servers == [
        StdioServer("a", "npx", ("-y", "x"), ("TOKEN",)),
        HttpServer("b", "https://b.example/mcp", "bearer"),
    ]
    assert len(notes) == 5
    assert "SSE is not supported" in notes[2]
    assert "secret-value" not in repr((servers, notes))


@pytest.mark.parametrize("text", ["", "[]", "{}", '{"mcpServers": []}', "[" * 100000])
def test_server_list_that_is_not_one(text):
    with pytest.raises(Refused):
        server_list.load(text)
