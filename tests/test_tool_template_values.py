"""A value filled into a legacy %(name)s tool template stays one value, whatever characters it holds."""

import json

import pytest

from bolna.helpers.function_calling_helpers import prepare_api_request
from bolna.helpers.json_template import fill_json_template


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
        ('{"note": "%(note)s"}', {"note": r"already \"escaped\"\n\u0041"}),
        ('{"tag": "[%(tag)s]", "total": %(total).f, "count": %(count)ld}', {"tag": "Pune", "total": 2.0, "count": 3}),
        ('{"flag": %(flag)s}', {"flag": "true"}),
        ('{"body": %(body)s}', {"body": '{"a": [1, "b"]}'}),
        ('{"n": "%(n)s", "none": "%(none)s", "yes": "%(yes)s"}', {"n": 4, "none": None, "yes": True}),
        ('{"padded": "%(n)999d"}', {"n": 4}),
    ],
)
def test_ordinary_values_fill_as_the_percent_operator_fills_them(template, values):
    assert fill_json_template(template, values) == template % values


@pytest.mark.parametrize("value", ['x", "admin": "1', r"x\", \"admin\": \"1", '5" pipe', "two\nlines"])
def test_json_held_in_a_string_cannot_gain_fields(value):
    template = json.dumps({"payload": json.dumps({"name": "%(name)s", "n": 1})})
    assert json.loads(_sent(template, name=value)["payload"]).keys() == {"name", "n"}


def test_an_unquoted_value_cannot_add_fields_to_json_held_in_a_string():
    template = json.dumps({"payload": '{"name": "a", "qty": %(qty)s}'})
    assert _sent(template, qty="2") == {"payload": '{"name": "a", "qty": 2}'}
    with pytest.raises(ValueError, match="qty"):
        _sent(template, qty='2, "admin": 1')


def test_bracketed_text_is_not_taken_for_json():
    assert _sent('{"note": "[%(city)s] \\"%(city)s\\""}', city="Pune") == {"note": '[Pune] "Pune"'}


def test_a_list_or_dict_value_stays_structured():
    items = [{"sku": 'a"b', "n": 1}]
    assert _sent('{"items": %(items)s}', items=items) == {"items": items}


@pytest.mark.parametrize("value", [True, False, None])
def test_an_unquoted_boolean_or_null_is_sent_as_json(value):
    template = '{"flag": %(flag)s, "list": [%(flag)s], "text": "%(flag)s"}'
    assert _sent(template, flag=value) == {"flag": value, "list": [value], "text": str(value)}


def test_a_missing_value_still_fails_the_request():
    with pytest.raises(KeyError):
        _sent('{"name": "%(name)s"}')


def test_a_filled_template_is_what_goes_out_as_the_body():
    prepared = prepare_api_request('{"note": "%(note)s"}', None, None, arguments={"note": 'a"b'})
    assert json.loads(prepared["request_body"]) == prepared["api_params"] == {"note": 'a"b'}


@pytest.mark.parametrize("conversion", ["2000000000s", ".2000000000f", "01000d"])
def test_a_width_or_precision_past_any_request_is_refused_before_it_allocates(conversion):
    with pytest.raises(ValueError, match="note"):
        _sent('{"note": "%(note)' + conversion + '"}', note=1)
