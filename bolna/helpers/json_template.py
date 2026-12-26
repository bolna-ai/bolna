"""Filling of JSON templates that hold %(name)s placeholders."""

import json
import re

from bolna.helpers.limits import OVERSIZED_FORMAT_NUMBER

_PLACEHOLDER = r"%%|%\((?P<name>[^)]*)\)(?P<conversion>[#0\- +]*\d*(?:\.\d*)?[hlL]?[diouxXeEfFgGcrsa])"
_PLACEHOLDER_IN_STRING = re.compile(_PLACEHOLDER)
_STRING_OR_PLACEHOLDER = re.compile(rf'(?P<string>"(?:[^"\\]|\\.)*")|{_PLACEHOLDER}', re.DOTALL)


def _loads_or_none(text):
    try:
        return json.loads(text, strict=False)
    except ValueError:
        return None


def _placeholder_text(match, values, unquoted=False):
    if OVERSIZED_FORMAT_NUMBER.search(match["conversion"]):
        raise ValueError(f"the width or precision of {match['name']} is too large")
    value = values[match["name"]]
    # Outside quotes %s must write true, false and null, not Python's True, False and None.
    literal = unquoted and match["conversion"].endswith("s") and (value is None or isinstance(value, bool))
    if literal or isinstance(value, (list, dict)):
        value = json.dumps(value)
    return ("%" + match["conversion"]) % (value,)


def _is_json_document(text):
    """Whether a string in a template holds JSON of its own, such as a serialised payload."""
    sample = _PLACEHOLDER_IN_STRING.sub("0", text)
    return '"' in text and isinstance(_loads_or_none(sample), (dict, list))


def _fill_json_string(literal, values):
    if not _PLACEHOLDER_IN_STRING.search(literal):
        return literal
    text = _loads_or_none(literal)
    if text is not None and _is_json_document(text):
        return json.dumps(fill_json_template(text, values), ensure_ascii=False)

    def fill(match):
        if match["name"] is None:
            return "%"
        value = _placeholder_text(match, values)
        try:
            # A value the model already escaped for JSON is used as it is.
            json.loads(f'"{value}"')
            return value
        except ValueError:
            return json.dumps(value, ensure_ascii=False)[1:-1]

    return _PLACEHOLDER_IN_STRING.sub(fill, literal)


def fill_json_template(template, values):
    """Fill the %(name)s placeholders of a JSON template so that a value can only ever be a value, never more JSON."""

    def fill(match):
        if match["string"] is not None:
            return _fill_json_string(match["string"], values)
        if match["name"] is None:
            return "%"
        value = _placeholder_text(match, values, unquoted=True)
        # Outside quotes a value may be any JSON value, or several of them for a list the template opened.
        if _loads_or_none(f"[{value}]") is None:
            raise ValueError(f"the value of {match['name']} is not valid JSON where the template uses it")
        return value

    return _STRING_OR_PLACEHOLDER.sub(fill, template)
