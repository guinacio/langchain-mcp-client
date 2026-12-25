"""From a JSON Schema to form fields, and from field values to arguments. No Streamlit here.

A field that a person did not fill in is not sent. The app never makes up a value.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal

from .convert import schema_errors

FieldKind = Literal["text", "integer", "number", "boolean", "choice", "choices", "json"]
SAFE = 2**53 - 1  # larger integers lose digits in a browser
MISSING: Any = object()


@dataclass(frozen=True)
class Field:
    name: str
    kind: FieldKind
    required: bool
    description: str = ""
    default: Any = None  # shown in the form, and sent when it stays there
    choices: tuple[Any, ...] = ()
    labels: tuple[str, ...] = ()
    minimum: int | float | None = None
    maximum: int | float | None = None
    long: bool = False


def fields(schema: dict[str, Any]) -> list[Field]:
    """One field for each property. Anything that has no simple widget becomes a JSON field."""
    root = _resolved(schema, schema)
    properties = root.get("properties")
    if not isinstance(properties, dict):
        return []
    required = root.get("required") if isinstance(root.get("required"), list) else []
    return [_safe_field(str(name), raw, name in required, schema) for name, raw in properties.items()]


def _safe_field(name: str, raw: Any, required: bool, root: dict[str, Any]) -> Field:
    try:
        return _field(name, raw, required, root)
    except (TypeError, ValueError, AttributeError, OverflowError, RecursionError):  # the schema itself is broken
        return Field(name, "json", required)


def needs_json(schema: dict[str, Any]) -> bool:
    """The arguments cannot be described by a list of properties."""
    root = _resolved(schema, schema)
    if fields(schema):
        return False
    return any(key in root for key in ("anyOf", "oneOf", "allOf", "patternProperties")) or (
        "additionalProperties" in root and root["additionalProperties"] is not False
    )


def _resolved(node: Any, root: dict[str, Any], depth: int = 0) -> dict[str, Any]:
    """Follow references inside the document."""
    if not isinstance(node, dict) or depth > 20:
        return {}
    ref = node.get("$ref")
    if not isinstance(ref, str):
        return node
    target: Any = root
    if not ref.startswith("#"):
        return {}
    for part in ref[1:].strip("/").split("/") if ref != "#" else []:
        target = target.get(part.replace("~1", "/").replace("~0", "~")) if isinstance(target, dict) else None
    rest = {key: value for key, value in node.items() if key != "$ref"}
    return {**_resolved(target, root, depth + 1), **rest}


def _field(name: str, raw: Any, required: bool, root: dict[str, Any]) -> Field:
    node = _without_null(_resolved(raw, root), root)
    about = node.get("description")
    base: dict[str, Any] = {
        "name": name,
        "required": required,
        "description": about if isinstance(about, str) else "",
        "default": node.get("default"),
    }
    kind = node.get("type")
    if "const" in node and "enum" not in node:
        node = {**node, "enum": [node["const"]]}
    if options := _options(node, root):
        return _choice(base, *options)
    if kind == "string":
        length = node.get("maxLength")
        return Field(kind="text", long=isinstance(length, int) and length > 300, **base)
    if kind in {"integer", "number"}:
        low, high = _limits(node, kind)
        if kind == "integer" and any(isinstance(v, int) and abs(v) > SAFE for v in (low, high, base["default"])):
            return Field(kind="json", **base)
        return Field(kind=kind, minimum=low, maximum=high, **base)
    if kind == "boolean":
        return Field(kind="boolean", **base)
    if kind == "array" and (options := _options(_resolved(node.get("items"), root), root)):
        chosen = _choice(base, *options)
        return Field(**{**chosen.__dict__, "kind": "choices", "default": base["default"]})
    return Field(kind="json", **base)


def _without_null(node: dict[str, Any], root: dict[str, Any]) -> dict[str, Any]:
    """`X or null` is a field of type X that can stay empty."""
    kind = node.get("type")
    if isinstance(kind, list):
        rest = [k for k in kind if k != "null"]
        return {**node, "type": rest[0] if len(rest) == 1 else None}
    for key in ("anyOf", "oneOf"):
        options = node.get(key)
        if isinstance(options, list):
            rest = [o for o in (_resolved(option, root) for option in options) if o.get("type") != "null"]
            if len(rest) == 1:
                return {**rest[0], **{k: v for k, v in node.items() if k != key}}
    return node


def _options(node: dict[str, Any], root: dict[str, Any]) -> tuple[tuple[Any, ...], tuple[str, ...]] | None:
    values = node.get("enum")
    if isinstance(values, list):
        values = [v for v in values if v is not None]
        names = node.get("enumNames")
        labels = names if isinstance(names, list) and len(names) == len(values) else values
        return (tuple(values), tuple(map(_label, labels))) if values else None
    for key in ("oneOf", "anyOf"):
        options = node.get(key)
        if isinstance(options, list) and options and all(isinstance(o, dict) and "const" in o for o in options):
            return tuple(o["const"] for o in options), tuple(_label(o.get("title", o["const"])) for o in options)
    return None


def _label(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _choice(base: dict[str, Any], values: tuple[Any, ...], labels: tuple[str, ...]) -> Field:
    if len(set(labels)) < len(labels):  # such as 1 and "1". A person must see the difference.
        labels = tuple(json.dumps(v, ensure_ascii=False) for v in values)
    if len(set(labels)) < len(labels):
        labels = tuple(f"{label} ({n})" for n, label in enumerate(labels, 1))
    default = base["default"] if base["default"] in values else None
    return Field(**{**base, "kind": "choice", "default": default, "choices": values, "labels": labels})


def _limits(node: dict[str, Any], kind: str) -> tuple[Any, Any]:
    def number(key: str) -> Any:
        value = node.get(key)
        return value if isinstance(value, int | float) and not isinstance(value, bool) else None

    low, high = number("minimum"), number("maximum")
    if kind == "integer":
        # A limit such as 0.5 has no meaning for the widget, so it stays with the schema check.
        low, high = (int(v) if v is not None and float(v).is_integer() else None for v in (low, high))
        above, below = number("exclusiveMinimum"), number("exclusiveMaximum")
        if low is None and above is not None and float(above).is_integer():
            low = int(above) + 1
        if high is None and below is not None and float(below).is_integer():
            high = int(below) - 1
    if low is not None and high is not None and low > high:
        return None, None  # nothing fits. The schema check says so.
    return low, high


def arguments(found: list[Field], values: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """The arguments to send, and a message for each problem. An empty field is left out."""
    sent: dict[str, Any] = {}
    problems: list[str] = []
    for field in found:
        value = values.get(field.name, MISSING)
        empty = value is MISSING or value is None or (value == "" and field.kind in {"text", "json"})
        if empty or (value == [] and not field.required):
            if field.required:
                problems.append(f"{field.name} is required.")
            continue
        if field.kind == "json":
            try:
                value = json.loads(value) if isinstance(value, str) else value
            except (ValueError, RecursionError):
                problems.append(f"{field.name} is not valid JSON.")
                continue
        elif field.kind == "integer":
            value = int(value)
        sent[field.name] = value
    return sent, problems


def parse(text: str) -> tuple[dict[str, Any], list[str]]:
    """Arguments written as JSON."""
    try:
        value = json.loads(text or "{}")
    except (ValueError, RecursionError) as error:
        line = getattr(error, "lineno", None)
        return {}, [f"This is not valid JSON{f', see line {line}' if line else ''}."]
    return (value, []) if isinstance(value, dict) else ({}, ["The arguments must be a JSON object."])


def check(values: dict[str, Any], schema: dict[str, Any]) -> list[str]:
    """Problems according to the schema of the server."""
    return schema_errors(values, schema) or []
