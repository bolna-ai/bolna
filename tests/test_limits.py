"""A named input limit is its default unless the environment holds a positive number of its kind, read at call time."""

import logging

import pytest

import bolna.helpers.limits as limits
from bolna.helpers.limits import LIMIT_EXCEEDED, Limit, describe_bytes

EXAMPLE_BYTES = Limit("EXAMPLE_BYTES", 10)
EXAMPLE_SECONDS = Limit("EXAMPLE_SECONDS", 10.0)


def test_the_default_holds_without_an_override():
    assert EXAMPLE_BYTES.current() == 10


def test_the_environment_overrides_the_default_at_call_time(monkeypatch):
    monkeypatch.setenv("BOLNA_EXAMPLE_BYTES", "40")
    assert EXAMPLE_BYTES.current() == 40
    monkeypatch.setenv("BOLNA_EXAMPLE_BYTES", "80")
    assert EXAMPLE_BYTES.current() == 80


def test_an_override_keeps_the_kind_of_the_default(monkeypatch):
    monkeypatch.setenv("BOLNA_EXAMPLE_BYTES", "2.5e3")
    monkeypatch.setenv("BOLNA_EXAMPLE_SECONDS", "2.5")
    assert EXAMPLE_BYTES.current() == 2500 and isinstance(EXAMPLE_BYTES.current(), int)
    assert EXAMPLE_SECONDS.current() == 2.5


@pytest.mark.parametrize("value", ["", "none", "0", "-5", "nan", "inf"])
def test_an_override_that_is_not_a_positive_number_is_ignored(monkeypatch, value):
    monkeypatch.setenv("BOLNA_EXAMPLE_BYTES", value)
    assert EXAMPLE_BYTES.current() == 10


@pytest.mark.parametrize("value", ["0.5", "1.9", "1e-5"])
def test_a_fraction_is_ignored_for_a_whole_number_limit(monkeypatch, value):
    monkeypatch.setenv("BOLNA_EXAMPLE_BYTES", value)
    assert EXAMPLE_BYTES.current() == 10


def test_a_refusal_logs_the_shared_prefix_with_the_limit_in_force_and_what_arrived(monkeypatch, caplog):
    monkeypatch.setenv("BOLNA_EXAMPLE_BYTES", "20")
    with caplog.at_level(logging.WARNING, logger="bolna.helpers.limits"):
        EXAMPLE_BYTES.exceeded(25, "example.test")
    assert caplog.messages == [f"{LIMIT_EXCEEDED} EXAMPLE_BYTES=20: 25 (example.test)"]


def test_every_limit_reads_the_environment_variable_named_after_it():
    defined = {name: value for name, value in vars(limits).items() if isinstance(value, Limit)}
    assert len(defined) == 9
    assert all(value.name == name for name, value in defined.items())


def test_a_byte_limit_reads_in_mebibytes_only_when_whole():
    assert describe_bytes(2 * 1024 * 1024) == "2 MiB"
    assert describe_bytes(500_000) == "500,000 bytes"
