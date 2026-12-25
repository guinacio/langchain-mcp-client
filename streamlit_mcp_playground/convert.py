"""From MCP objects to the shared types. Pure functions."""

from __future__ import annotations

import base64
import binascii
import json
import time
from collections.abc import Iterable
from typing import Any

import jsonschema
from mcp import types as mcp
from referencing import Registry
from referencing.exceptions import Unresolvable

from .types import ContentBlock, PromptArgument, PromptInfo, ResourceInfo, ToolInfo

CHECK_LIMIT = 1.0  # seconds for one schema check
UNSURE = {"anyOf", "oneOf", "not", "if", "then", "else", "additionalProperties", "unevaluatedProperties", "contains"}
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


class _Check:
    """The rules of `jsonschema`, but safe for a schema and a value that a stranger chose.

    A regular expression could block the whole app, so none runs. All of it together has a time limit, because a small
    schema can refer to itself in a way that takes years to check. `skipped` tells that a rule was left out.
    """

    def __init__(self, schema: dict[str, Any]) -> None:
        kind = jsonschema.validators.validator_for(schema, default=jsonschema.Draft202012Validator)
        self._end = time.monotonic() + CHECK_LIMIT
        self.skipped = False
        self._has_patterns = _mentions(schema, "patternProperties")
        rules = {**kind.VALIDATORS, "uniqueItems": _unique, "pattern": self._skip, "patternProperties": self._skip}
        for name in ("additionalProperties", "unevaluatedProperties"):  # these two run the expressions as well
            if name in rules:
                rules[name] = self._unless_patterns(rules[name])
        self._kind = jsonschema.validators.extend(kind, {name: self._timed(rule) for name, rule in rules.items()})

    def errors(self, value: Any, schema: dict[str, Any]) -> list[jsonschema.ValidationError]:
        if next(self._kind(self._kind.META_SCHEMA).iter_errors(schema), None):
            raise ValueError("The schema is not valid.")
        self.skipped = False
        return sorted(
            self._kind(schema, registry=Registry()).iter_errors(value), key=lambda e: list(map(str, e.absolute_path))
        )

    def _timed(self, rule: Any) -> Any:
        def run(*arguments: Any) -> Any:
            if time.monotonic() > self._end:
                raise ValueError("The schema takes too long to check.")
            return rule(*arguments)

        return run

    def _skip(self, *_: Any) -> None:
        self.skipped = True

    def _unless_patterns(self, rule: Any) -> Any:
        def run(checker: Any, limit: Any, value: Any, schema: Any) -> Any:
            return self._skip() if self._has_patterns else rule(checker, limit, value, schema)

        return run


def _mentions(node: Any, key: str) -> bool:
    inside = node.values() if isinstance(node, dict) else node if isinstance(node, list) else ()
    return (isinstance(node, dict) and key in node) or any(_mentions(item, key) for item in inside)


def _unique(_checker: Any, wanted: Any, value: Any, _schema: Any) -> Any:
    """The rule of the library compares each item with each other one, which takes hours for a long list."""
    if wanted and isinstance(value, list):
        same = [json.dumps(item, sort_keys=True) for item in value]
        if len(set(same)) < len(same):
            yield jsonschema.ValidationError("The list has the same item more than once.")


def schema_errors(value: Any, schema: dict[str, Any]) -> list[str] | None:
    """Messages for each problem. None when the schema cannot be used, or when the answer is not sure."""
    try:
        check = _Check(schema)
        found = check.errors(value, schema)
        if check.skipped:  # then these rules can say "wrong" about a good value
            sure = [e for e in found if not UNSURE & set(map(str, e.absolute_schema_path))]
            if found and not sure:
                return None
            found = sure
        return [_message(error) for error in found[:5]]
    except (jsonschema.SchemaError, Unresolvable, RecursionError, TypeError, ValueError, AttributeError):
        return None


def expands_to_more(schema: dict[str, Any], limit: int = 20_000) -> bool:
    """Whether the schema has more than `limit` parts after each reference is replaced by what it points to."""
    left = limit

    def walk(node: Any, path: tuple[str, ...]) -> None:
        nonlocal left
        left -= 1
        if left < 0:
            raise OverflowError
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str) and ref.startswith("#") and ref not in path:
                walk(_at(schema, ref), (*path, ref))
            for key, item in node.items():
                if key not in {"$defs", "definitions"}:
                    walk(item, path)
        elif isinstance(node, list):
            for item in node:
                walk(item, path)

    try:
        walk(schema, ())
    except (OverflowError, RecursionError):
        return True
    return False


def _at(schema: Any, ref: str) -> Any:
    for part in ref[1:].strip("/").split("/") if ref != "#" else []:
        schema = schema.get(part.replace("~1", "/").replace("~0", "~")) if isinstance(schema, dict) else None
    return schema


def _message(error: jsonschema.ValidationError) -> str:
    where = ".".join(str(part) for part in error.absolute_path)
    text = error.message if len(error.message) <= 200 else error.message[:200] + "..."
    return f"{where}: {text}" if where else text
