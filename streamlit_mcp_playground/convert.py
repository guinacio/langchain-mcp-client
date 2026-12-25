"""From MCP objects to the shared types. Pure functions."""

from __future__ import annotations

import base64
import binascii
from collections.abc import Iterable
from typing import Any

import jsonschema
from mcp import types as mcp
from referencing import Registry
from referencing.exceptions import Unresolvable

from .types import ContentBlock, PromptArgument, PromptInfo, ResourceInfo, ToolInfo

UI_KEYS = {"ui", "ui/resourceUri"}


def tool(raw: mcp.Tool) -> ToolInfo:
    notes = raw.annotations
    return ToolInfo(
        name=raw.name,
        title=raw.title or (notes.title if notes else None) or raw.name.replace("_", " ").strip().capitalize(),
        description=raw.description or "",
        input_schema=raw.input_schema or {"type": "object"},
        output_schema=raw.output_schema,
        read_only=notes.read_only_hint if notes else None,
        destructive=notes.destructive_hint if notes else None,
        has_ui=bool(UI_KEYS & set(raw.meta or {})),
    )


def resource(raw: mcp.Resource) -> ResourceInfo:
    return ResourceInfo(str(raw.uri), raw.title or raw.name, raw.description or "", raw.mime_type)


def template(raw: mcp.ResourceTemplate) -> ResourceInfo:
    return ResourceInfo(raw.uri_template, raw.title or raw.name, raw.description or "", raw.mime_type, template=True)


def prompt(raw: mcp.Prompt) -> PromptInfo:
    arguments = tuple(PromptArgument(a.name, a.description or "", bool(a.required)) for a in raw.arguments or ())
    return PromptInfo(raw.name, raw.title or raw.name, raw.description or "", arguments)


def _bytes(data: str) -> bytes:
    try:
        return base64.b64decode(data, validate=False)
    except (binascii.Error, ValueError):
        return b""


def block(raw: Any) -> ContentBlock:
    match raw:
        case mcp.TextContent():
            return ContentBlock("text", text=raw.text)
        case mcp.ImageContent():
            return ContentBlock("image", data=_bytes(raw.data), mime=raw.mime_type)
        case mcp.AudioContent():
            return ContentBlock("audio", data=_bytes(raw.data), mime=raw.mime_type)
        case mcp.ResourceLink():
            return ContentBlock("link", text=raw.title or raw.name, uri=str(raw.uri), mime=raw.mime_type)
        case mcp.EmbeddedResource():
            return contents(raw.resource)
    return ContentBlock("text", text=f"(content of type {type(raw).__name__}, which this app does not know)")


def contents(raw: mcp.TextResourceContents | mcp.BlobResourceContents) -> ContentBlock:
    if isinstance(raw, mcp.TextResourceContents):
        return ContentBlock("text", text=raw.text, uri=str(raw.uri), mime=raw.mime_type)
    kind = "image" if (raw.mime_type or "").startswith("image/") else "file"
    return ContentBlock(kind, data=_bytes(raw.blob), uri=str(raw.uri), mime=raw.mime_type)


def blocks(raw: Iterable[Any]) -> tuple[ContentBlock, ...]:
    return tuple(block(item) for item in raw)


# Schema checks ------------------------------------------------------------------------------------------------


def _without_patterns(schema: Any) -> Any:
    """A server chooses the schema. A regular expression in it could block the whole app, so none is run."""
    if isinstance(schema, dict):
        return {k: _without_patterns(v) for k, v in schema.items() if not _is_pattern(k, v)}
    if isinstance(schema, list):
        return [_without_patterns(item) for item in schema]
    return schema


def _is_pattern(key: str, value: Any) -> bool:
    # A property can also be named "pattern". Then its value is a schema, not a string.
    return (key == "pattern" and isinstance(value, str)) or (key == "patternProperties" and isinstance(value, dict))


def schema_errors(value: Any, schema: dict[str, Any]) -> list[str] | None:
    """Messages for each problem. None when the schema itself cannot be used. References stay in the document."""
    schema = _without_patterns(schema)
    try:
        checker = jsonschema.validators.validator_for(schema, default=jsonschema.Draft202012Validator)
        checker.check_schema(schema)
        found = sorted(checker(schema, registry=Registry()).iter_errors(value), key=lambda e: list(map(str, e.path)))
        return [_message(error) for error in found[:5]]
    except (jsonschema.SchemaError, Unresolvable, RecursionError, TypeError, ValueError, AttributeError):
        return None


def _message(error: jsonschema.ValidationError) -> str:
    where = ".".join(str(part) for part in error.absolute_path)
    text = error.message if len(error.message) <= 200 else error.message[:200] + "..."
    return f"{where}: {text}" if where else text
