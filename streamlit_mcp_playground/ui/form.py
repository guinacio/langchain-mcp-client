"""Draws the fields of `forms.py` with Streamlit widgets."""

from __future__ import annotations

import json
import zlib
from typing import Any

import streamlit as st

from ..forms import Field
from ..render import plain

state = st.session_state
EMPTY = "Not sent"


def draw(fields: list[Field], key: str) -> dict[str, Any]:
    """Draw all fields, and return what a person entered. Long ones take a row, short ones share it."""
    values: dict[str, Any] = {}
    row: list[Field] = []
    for field in [*fields, None]:
        wide = field is None or field.kind in {"text", "json", "choices"}
        if row and (wide or len(row) == 3):
            for column, short in zip(st.columns(3), row, strict=False):
                with column:
                    values[short.name] = _one(short, f"{key}|{short.name}")
            row = []
        if field is None:
            break
        if wide:
            values[field.name] = _one(field, f"{key}|{field.name}")
        else:
            row.append(field)
    return values


def _key(field: Field, key: str) -> str:
    """A field that changed on the server is a new field. An old value could be impossible now."""
    limits = json.dumps([field.kind, field.labels, field.minimum, field.maximum, field.default], default=str)
    return f"{key}|{zlib.crc32(limits.encode())}"


def _keep(key: str) -> None:
    """A widget that is not on the page loses its value, so there is a copy for the way back.

    This also runs as `on_change`, because a click on another page can come before the next drawing of the field.
    """
    state.saved[key] = state.get(key)


def _restore(key: str) -> None:
    if key not in state and key in state.saved:
        state[key] = state.saved[key]


def _one(field: Field, key: str) -> Any:
    key = _key(field, key)
    _restore(key)
    _widget(field, key, {} if key in state else _default(field))
    _keep(key)
    return _value(field, state[key])


def _value(field: Field, raw: Any) -> Any:
    """From what the widget holds to the value of the argument."""
    if field.kind == "boolean":
        return {"Yes": True, "No": False}.get(raw)
    if field.kind == "choice":
        return None if raw is None else field.choices[raw]
    if field.kind == "choices":
        return [field.choices[i] for i in raw or []]
    return raw


def _raw(field: Field, value: Any) -> Any:
    """The other direction. Raises ValueError when the widget cannot hold the value."""
    if field.kind == "json":
        return json.dumps(value, ensure_ascii=False)
    if field.kind == "boolean" and isinstance(value, bool):
        return "Yes" if value else "No"
    if field.kind == "choice":
        return _index(field, value)
    if field.kind == "choices" and isinstance(value, list):
        return [_index(field, one) for one in value]
    if field.kind == "text" and isinstance(value, str) and (field.long or "\n" not in value):
        return value
    if field.kind in {"integer", "number"} and isinstance(value, int | float) and not isinstance(value, bool):
        low, high = field.minimum, field.maximum
        inside = (low is None or value >= low) and (high is None or value <= high) and abs(value) < 2**53
        if inside and (field.kind == "number" or value == int(value)):
            return int(value) if field.kind == "integer" else float(value)
    raise ValueError


def _index(field: Field, value: Any) -> int:
    for index, choice in enumerate(field.choices):
        if type(choice) is type(value) and choice == value:  # 1 is not True
            return index
    raise ValueError


def read(fields: list[Field], key: str) -> dict[str, Any]:
    """What a person entered, also when the fields are not on the page now."""
    keys = {f.name: _key(f, f"{key}|{f.name}") for f in fields}
    return {f.name: _value(f, state.saved[keys[f.name]]) for f in fields if keys[f.name] in state.saved}


def write(fields: list[Field], key: str, values: dict[str, Any]) -> str | None:
    """Put values into the fields. When one does not fit, change nothing and return its name."""
    known = {f.name: f for f in fields}
    raw: dict[str, Any] = {}
    for name, value in values.items():
        try:
            raw[name] = _raw(known[name], value)
        except (KeyError, ValueError):
            return name
    for name, field in known.items():
        empty = [] if field.kind == "choices" else None
        state.saved[_key(field, f"{key}|{name}")] = raw.get(name, empty)
    return None


def json_editor(key: str) -> str:
    key = f"json|{key}"
    _restore(key)
    about = "Arguments as JSON"
    text = st.text_area(about, key=key, height=180, placeholder="{}", on_change=_keep, args=(key,))
    _keep(key)
    return text


def get_json(key: str) -> str:
    return state.saved.get(f"json|{key}") or ""


def set_json(key: str, text: str) -> None:
    state[f"json|{key}"] = state.saved[f"json|{key}"] = text


def _default(field: Field) -> dict[str, Any]:
    default = field.default
    if field.kind == "text":
        return {"value": default if isinstance(default, str) else None}
    if field.kind in {"integer", "number"}:
        good = isinstance(default, int | float) and not isinstance(default, bool)
        good = good and (field.minimum is None or default >= field.minimum)
        good = good and (field.maximum is None or default <= field.maximum)
        return {"value": (int if field.kind == "integer" else float)(default) if good else None}
    if field.kind == "boolean":
        return {"index": None if not isinstance(default, bool) else 0 if default else 1}
    if field.kind == "choice":
        return {"index": field.choices.index(default) if default in field.choices else None}
    if field.kind == "choices":
        chosen = default if isinstance(default, list) else []
        return {"default": [i for i, c in enumerate(field.choices) if c in chosen]}
    return {"value": None if default is None else json.dumps(default, ensure_ascii=False)}


def _widget(field: Field, key: str, first: dict[str, Any]) -> None:
    label = plain(field.name) or "value"
    about = " ".join([plain(field.description), "Required." if field.required else ""]).strip()
    empty = "Required" if field.required else EMPTY
    common: dict[str, Any] = {"help": about or None, "key": key, "on_change": _keep, "args": (key,), **first}
    chosen = {"options": range(len(field.choices)), "format_func": lambda i: field.labels[i]}
    if field.kind == "text":
        (st.text_area if field.long else st.text_input)(label, placeholder=empty, **common)
    elif field.kind in {"integer", "number"}:
        make = int if field.kind == "integer" else float
        low, high = (None if v is None else make(v) for v in (field.minimum, field.maximum))
        step = 1 if field.kind == "integer" else None
        st.number_input(label, min_value=low, max_value=high, step=step, placeholder=empty, **common)
    elif field.kind == "boolean":
        st.selectbox(label, ["Yes", "No"], placeholder=empty, **common)
    elif field.kind == "choice":
        st.selectbox(label, placeholder=empty, **chosen, **common)
    elif field.kind == "choices":
        st.multiselect(label, placeholder=empty, **chosen, **common)
    else:
        st.text_area(label, placeholder=f"JSON. {empty}", height=80, **common)
