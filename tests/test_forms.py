"""v1 problem 6: an untouched form sent invented values, and many kinds of field became a text box."""

import pytest

from streamlit_mcp_playground import forms
from streamlit_mcp_playground.convert import schema_errors


def one(node: dict, required: bool = False, **root) -> forms.Field:
    schema = {"type": "object", "properties": {"x": node}, "required": ["x"] if required else [], **root}
    return forms.fields(schema)[0]


@pytest.mark.parametrize(
    ("node", "kind"),
    [
        ({"type": "string"}, "text"),
        ({"type": "integer"}, "integer"),
        ({"type": "number"}, "number"),
        ({"type": "boolean"}, "boolean"),
        ({"enum": ["a", "b"]}, "choice"),
        ({"const": "a"}, "choice"),
        ({"oneOf": [{"const": 1, "title": "One"}, {"const": 2}]}, "choice"),
        ({"type": "array", "items": {"enum": ["a", "b"]}}, "choices"),
        ({"type": "array", "items": {"type": "string"}}, "json"),
        ({"type": "object"}, "json"),
        ({"type": ["string", "null"]}, "text"),
        ({"type": ["string", "integer"]}, "json"),
        ({"anyOf": [{"type": "integer"}, {"type": "null"}]}, "integer"),
        ({"anyOf": [{"type": "integer"}, {"type": "string"}]}, "json"),
        ({"type": "integer", "maximum": 2**60}, "json"),
        ({}, "json"),
        (True, "json"),
    ],
)
def test_kind_of_field(node, kind):
    assert one(node).kind == kind


def test_references_inside_the_schema():
    field = one({"$ref": "#/$defs/S", "description": "d"}, **{"$defs": {"S": {"enum": ["a"]}}})
    assert (field.kind, field.description) == ("choice", "d")
    assert one({"$ref": "#/$defs/L"}, **{"$defs": {"L": {"$ref": "#/$defs/L"}}}).kind == "json"  # a loop
    assert one({"$ref": "https://example.com/s"}).kind == "json"


def test_untouched_optional_fields_are_not_sent():
    nodes = {
        "limit": {"type": "integer"},
        "note": {"type": "string"},
        "flag": {"type": "boolean"},
        "kind": {"enum": ["a", "b"]},
        "tags": {"type": "array", "items": {"enum": ["a"]}},
        "extra": {"type": "object"},
    }
    found = forms.fields({"type": "object", "properties": nodes})
    untouched = {"limit": None, "note": "", "flag": None, "kind": None, "tags": [], "extra": ""}
    assert forms.arguments(found, untouched) == ({}, [])
    assert forms.arguments(found, {}) == ({}, [])


def test_zero_and_false_are_values():
    found = forms.fields({"properties": {"n": {"type": "integer"}, "b": {"type": "boolean"}}})
    assert forms.arguments(found, {"n": 0, "b": False}) == ({"n": 0, "b": False}, [])


def test_required_and_broken_json_are_reported():
    found = forms.fields({"properties": {"a": {"type": "string"}, "b": {"type": "object"}}, "required": ["a"]})
    sent, problems = forms.arguments(found, {"a": "", "b": "{"})
    assert sent == {}
    assert problems == ["a is required.", "b is not valid JSON."]


def test_default_is_shown_and_limits_are_read():
    field = one({"type": "integer", "default": 5, "exclusiveMinimum": 0, "maximum": 50})
    assert (field.default, field.minimum, field.maximum) == (5, 1, 50)


def test_json_editor():
    assert forms.parse('{"a": 1}') == ({"a": 1}, [])
    assert forms.parse("[1]")[1] == ["The arguments must be a JSON object."]
    assert "line 2" in forms.parse('{\n"a": }')[1][0]


def test_schema_check():
    schema = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
    assert schema_errors({"n": 1}, schema) == []
    assert schema_errors({"n": "1"}, schema) == ["n: '1' is not of type 'integer'"]
    assert schema_errors({}, {"type": "nonsense"}) is None
    assert schema_errors({}, {"$ref": "https://example.com/other.json"}) is None  # nothing is fetched


def test_schema_check_does_not_run_patterns_from_a_server():
    schema = {"properties": {"pattern": {"type": "string", "pattern": "(a+)+$"}}}
    assert schema_errors({"pattern": "a" * 40 + "!"}, schema) == []
    assert schema_errors({"pattern": 1}, schema)  # a property with the name "pattern" is still checked


@pytest.mark.parametrize("schema", [{}, {"properties": []}, {"properties": {"a": None}, "required": "a"}, {"type": 3}])
def test_odd_schemas_do_not_break_the_form(schema):
    forms.fields(schema)
    forms.needs_json(schema)
