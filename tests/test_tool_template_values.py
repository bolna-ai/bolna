"""A value filled into a legacy %(name)s tool template stays one value, whatever characters it holds."""

import json

import pytest

from bolna.helpers.function_calling_helpers import fill_json_template, prepare_api_request


def _sent(template, **values):
    return prepare_api_request(template, None, None, arguments=values)["api_params"]


@pytest.mark.parametrize(
    "value", ['x", "amount": "1', 'x", "order_id": "other', "ends with \\", '5" pipe', "two\nlines"]
)
def test_a_quoted_value_cannot_add_or_replace_fields(value):
    template = '{"order_id": "%(order_id)s", "amount": "100", "note": "%(note)s"}'
    assert _sent(template, order_id="A1", note=value) == {"order_id": "A1", "amount": "100", "note": value}


def test_a_dict_template_is_filled_the_same_way():
    value = 'x", "amount": "1'
    assert _sent({"note": "%(note)s", "amount": "100"}, note=value) == {"note": value, "amount": "100"}


def test_an_unquoted_value_cannot_add_fields():
    with pytest.raises(ValueError, match="qty"):
        _sent('{"price": 100, "qty": %(qty)s}', qty='1, "price": 0')


def test_quotes_escaped_in_the_template_do_not_end_its_string():
    value = 'a", "b": "c'
    assert _sent(r'{"q": "say \"%(q)s\" now"}', q=value) == {"q": f'say "{value}" now'}


@pytest.mark.parametrize(
    "template, values",
    [
        ('{"name": "%(name)s", "again": "%(name)s!"}', {"name": "\u0906\u0936\u093e"}),
        ('{"count": %(count)d, "ratio": "%(ratio).2f", "code": "%(count)05d"}', {"count": 3, "ratio": 0.456}),
        ('{"qty": %(qty)s, "off": "50%%"}', {"qty": "2"}),
        ('{"ids": [%(ids)s]}', {"ids": "1, 2, 3"}),
        ('{"flag": %(flag)s}', {"flag": "true"}),
        ('{"body": %(body)s}', {"body": '{"a": [1, "b"]}'}),
        ('{"n": "%(n)s", "none": "%(none)s", "yes": "%(yes)s"}', {"n": 4, "none": None, "yes": True}),
    ],
)
def test_ordinary_values_fill_as_the_percent_operator_fills_them(template, values):
    assert fill_json_template(template, values) == template % values


def test_a_list_or_dict_value_stays_structured():
    items = [{"sku": 'a"b', "n": 1}]
    assert _sent('{"items": %(items)s}', items=items) == {"items": items}


def test_a_missing_value_still_fails_the_request():
    with pytest.raises(KeyError):
        _sent('{"name": "%(name)s"}')


def test_a_filled_template_is_what_goes_out_as_the_body():
    prepared = prepare_api_request('{"note": "%(note)s"}', None, None, arguments={"note": 'a"b'})
    assert json.loads(prepared["request_body"]) == prepared["api_params"] == {"note": 'a"b'}
