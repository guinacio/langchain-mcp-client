"""The shared types. No logic. See docs/v2/plan.md, section 7.2."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

# Servers ------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class StdioServer:
    name: str
    command: str
    args: tuple[str, ...] = ()
    env_names: tuple[str, ...] = ()  # names only, values are read at start
    cwd: str | None = None


@dataclass(frozen=True)
class HttpServer:
    name: str
    url: str
    auth: Literal["none", "bearer", "header", "oauth"] = "none"
    header_name: str | None = None  # the secret itself is never stored here
    client_id: str | None = None  # for OAuth servers that need a client registered in advance


Server = StdioServer | HttpServer
ConnectionStatus = Literal["connecting", "ready", "needs_sign_in", "failed", "closed"]
ToolKind = Literal["read", "write", "destroy", "unmarked"]


@dataclass(frozen=True)
class ToolInfo:
    name: str
    title: str
    description: str
    input_schema: dict[str, Any]
    output_schema: dict[str, Any] | None = None
    read_only: bool | None = None  # what the server says. None when it says nothing.
    destructive: bool | None = None
    has_ui: bool = False


@dataclass(frozen=True)
class ResourceInfo:
    uri: str  # an address, or a template with {names}
    name: str
    description: str
    mime: str | None = None
    template: bool = False


@dataclass(frozen=True)
class PromptArgument:
    name: str
    description: str
    required: bool


@dataclass(frozen=True)
class PromptInfo:
    name: str
    title: str
    description: str
    arguments: tuple[PromptArgument, ...] = ()


@dataclass(frozen=True)
class ServerView:
    """A copy that pages may read."""

    server: Server
    status: ConnectionStatus
    error: str | None = None
    protocol: str | None = None
    tools: tuple[ToolInfo, ...] = ()
    resources: tuple[ResourceInfo, ...] = ()
    prompts: tuple[PromptInfo, ...] = ()
    log: str = ""  # the end of what a stdio server wrote to stderr
    example: bool = False
    hue: int = 0  # which color and icon the server has


# Results ------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ContentBlock:
    kind: Literal["text", "image", "audio", "link", "file"]
    text: str = ""
    data: bytes = b""
    mime: str | None = None
    uri: str | None = None


CallStatus = Literal["waiting", "running", "done", "error", "declined", "cancelled"]


@dataclass(frozen=True)
class ToolCall:
    id: str
    server: str
    tool: str
    arguments: dict[str, Any]
    caller: Literal["model", "person"]
    status: CallStatus
    started_at: datetime
    kind: ToolKind = "unmarked"
    offset_ms: int = 0  # since the start of the turn, without the time a person needed to answer
    duration_ms: int | None = None  # without the time a person needed to answer
    content: tuple[ContentBlock, ...] = ()
    structured: Any | None = None  # any JSON value
    schema_ok: bool | None = None  # None when there is no output schema, or it could not be checked
    schema_error: str | None = None
    error: str | None = None
    progress: str | None = None
    asked: bool = False  # a person allowed or declined it


@dataclass(frozen=True)
class Fetch:
    """One read of a resource, or one filled in prompt."""

    id: str
    server: str
    label: str
    status: Literal["running", "done", "error"]
    content: tuple[ContentBlock, ...] = ()
    messages: tuple[tuple[Literal["user", "assistant"], ContentBlock], ...] = ()  # prompts only
    duration_ms: int | None = None
    error: str | None = None


@dataclass(frozen=True)
class ModelStep:
    id: str
    offset_ms: int
    duration_ms: int | None


# Questions for the person -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Ask:
    id: str
    kind: Literal["approval", "form", "url", "sign_in"]  # a server can cause "form" and "url", only the app "sign_in"
    server: str
    call_id: str | None
    message: str
    schema: dict[str, Any] | None = None
    url: str | None = None
    arguments: dict[str, Any] | None = None  # for an approval
    tool: ToolInfo | None = None  # for an approval


@dataclass(frozen=True)
class Answer:
    ask_id: str
    action: Literal["accept", "decline", "cancel"]
    content: dict[str, Any] | None = None


# One chat turn ------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TextDelta:
    step: str  # the id of the model step that wrote it
    text: str


@dataclass(frozen=True)
class ModelStepChanged:
    step: ModelStep


@dataclass(frozen=True)
class ToolCallChanged:
    call: ToolCall


@dataclass(frozen=True)
class AskOpened:
    ask: Ask


@dataclass(frozen=True)
class AskClosed:
    ask_id: str


@dataclass(frozen=True)
class RunFinished:
    stopped: bool = False


@dataclass(frozen=True)
class RunFailed:
    error: str


RunEvent = TextDelta | ModelStepChanged | ToolCallChanged | AskOpened | AskClosed | RunFinished | RunFailed


@dataclass(frozen=True)
class Attachment:
    """Something a person adds to the next question, such as the result of a call."""

    server: str
    label: str
    text: str


@dataclass(frozen=True)
class TurnView:
    """What the events of one turn add up to."""

    id: str
    question: str
    attachment: Attachment | None = None
    status: Literal["running", "done", "stopped", "failed"] = "running"
    steps: tuple[ModelStep | ToolCall, ...] = ()
    texts: tuple[str, ...] = ()  # one for each model step that wrote something
    asks: tuple[Ask, ...] = ()
    error: str | None = None
    elapsed_ms: int = 0


Policy = Literal["unless_read_only", "always", "never"]


@dataclass(frozen=True)
class ModelChoice:
    provider: Literal["demo", "openai", "anthropic", "google", "ollama"] = "demo"
    model: str = ""
    base_url: str | None = None  # Ollama only
    key: str | None = field(default=None, repr=False)  # in memory only
