"""Tests for the legacy ``%(field)s`` param template handling in prepare_api_request.

A literal ``%`` in a JSON string value (e.g. "10% off", "a%20b", "%Y-%m-%d") must
be preserved, while ``%(name)s`` placeholders are still substituted.
"""

from bolna.helpers.function_calling_helpers import prepare_api_request


def test_legacy_template_with_stray_percent_and_placeholder():
    param = '{"id": "%(id)s", "note": "10% off"}'
    result = prepare_api_request(param, None, None, id="A1")
    assert result["request_body"] == '{"id": "A1", "note": "10% off"}'
    assert result["api_params"] == {"id": "A1", "note": "10% off"}


def test_legacy_template_with_url_encoded_percent():
    param = '{"url": "https://example.com/a%20b"}'
    result = prepare_api_request(param, None, None)
    assert result["request_body"] == '{"url": "https://example.com/a%20b"}'
    assert result["api_params"] == {"url": "https://example.com/a%20b"}


def test_legacy_template_with_date_format_percent():
    param = '{"when": "%Y-%m-%d"}'
    result = prepare_api_request(param, None, None)
    assert result["request_body"] == '{"when": "%Y-%m-%d"}'
    assert result["api_params"] == {"when": "%Y-%m-%d"}


def test_missing_placeholder_defaults_to_empty():
    param = '{"a": "%(x)s"}'
    result = prepare_api_request(param, None, None)
    assert result["request_body"] == '{"a": ""}'
    assert result["api_params"] == {"a": ""}


def test_dict_param_without_var_markers_with_literal_percent():
    param = {"note": "10% off", "id": "%(id)s"}
    result = prepare_api_request(param, None, None, id="A1")
    assert result["api_params"] == {"note": "10% off", "id": "A1"}


def test_complex_value_placeholder_is_json_encoded():
    param = '{"ids": %(ids)s}'
    result = prepare_api_request(param, None, None, ids=["a", "b"])
    assert result["request_body"] == '{"ids": ["a", "b"]}'
    assert result["api_params"] == {"ids": ["a", "b"]}


def test_pure_placeholder_template_still_substitutes():
    param = '{"id": "%(id)s"}'
    result = prepare_api_request(param, None, None, id="A1")
    assert result["request_body"] == '{"id": "A1"}'
    assert result["api_params"] == {"id": "A1"}
