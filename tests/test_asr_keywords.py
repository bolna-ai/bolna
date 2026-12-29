import pytest

from bolna.helpers.asr_keywords import keyword_entries, keyword_terms, keyword_weights


@pytest.mark.parametrize(
    "keywords,expected",
    [
        ("bolna", ["bolna"]),
        ("bolna:2", ["bolna"]),
        ("bolna:2.5", ["bolna"]),
        ("bolna, account number:3", ["bolna", "account number"]),
        ("3:30 pm", ["3:30 pm"]),
        ("acme:corp:2", ["acme:corp"]),
        ("", []),
        (None, []),
        (" , ,bolna, ", ["bolna"]),
        (":2", []),
    ],
)
def test_keyword_terms_drops_weights(keywords, expected):
    assert keyword_terms(keywords) == expected


def test_keyword_entries_preserves_the_agents_own_syntax():
    assert keyword_entries(" bolna:5 , plivo ") == ["bolna:5", "plivo"]
    assert keyword_entries(None) == []


@pytest.mark.parametrize(
    "keywords,expected",
    [
        ("bolna", [("bolna", None)]),
        ("bolna:2", [("bolna", 2.0)]),
        ("bolna, account number:-3.5", [("bolna", None), ("account number", -3.5)]),
        ("3:30 pm", [("3:30 pm", None)]),
        ("acme:corp:2", [("acme:corp", 2.0)]),
        (None, []),
        (":2", []),
    ],
)
def test_keyword_weights_splits_each_entry_into_term_and_weight(keywords, expected):
    assert keyword_weights(keywords) == expected
