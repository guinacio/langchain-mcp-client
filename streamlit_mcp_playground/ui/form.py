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


def _one(field: Field, key: str) -> Any:
    # A field that changed on the server is a new field. An old value could be impossible now.
    limits = json.dumps([field.kind, field.labels, field.minimum, field.maximum, field.default], default=str)
    key = f"{key}|{zlib.crc32(limits.encode())}"
    # A widget that is not on the page loses its value. Keep a copy for the way back.
    if key not in state and key in state.saved:
        state[key] = state.saved[key]
    value = _widget(field, key, {} if key in state else _default(field))
    state.saved[key] = state.get(key)
    return value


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


def _widget(field: Field, key: str, first: dict[str, Any]) -> Any:
    label = plain(field.name) or "value"
    about = " ".join([plain(field.description), "Required." if field.required else ""]).strip()
    common: dict[str, Any] = {"help": about or None, "key": key, **first}
    empty = "Required" if field.required else EMPTY
    if field.kind == "text":
        return (
            st.text_area(label, placeholder=empty, **common)
            if field.long
            else st.text_input(label, placeholder=empty, **common)
        )
    if field.kind in {"integer", "number"}:
        make = int if field.kind == "integer" else float
        low, high = (None if v is None else make(v) for v in (field.minimum, field.maximum))
        step = 1 if field.kind == "integer" else None
        return st.number_input(label, min_value=low, max_value=high, step=step, placeholder=empty, **common)
    if field.kind == "boolean":
        return {"Yes": True, "No": False, None: None}[st.selectbox(label, ["Yes", "No"], placeholder=empty, **common)]
    if field.kind == "choice":
        index = st.selectbox(
            label, range(len(field.choices)), format_func=lambda i: field.labels[i], placeholder=empty, **common
        )
        return None if index is None else field.choices[index]
    if field.kind == "choices":
        found = st.multiselect(
            label, range(len(field.choices)), format_func=lambda i: field.labels[i], placeholder=empty, **common
        )
        return [field.choices[i] for i in found]
    return st.text_area(label, placeholder=f"JSON. {empty}", height=80, **common)
