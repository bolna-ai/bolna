"""A named input limit is its default unless the environment holds a positive number for it, read at call time."""

import logging

import pytest

from bolna.helpers.limits import LIMIT_EXCEEDED, describe_bytes, limit, log_limit_exceeded


def test_the_default_holds_without_an_override():
    assert limit("EXAMPLE_BYTES", 10) == 10


def test_the_environment_overrides_the_default_at_call_time(monkeypatch):
    monkeypatch.setenv("BOLNA_EXAMPLE_BYTES", "40")
    assert limit("EXAMPLE_BYTES", 10) == 40
    monkeypatch.setenv("BOLNA_EXAMPLE_BYTES", "80")
    assert limit("EXAMPLE_BYTES", 10) == 80


def test_an_override_keeps_the_type_of_the_default(monkeypatch):
    monkeypatch.setenv("BOLNA_EXAMPLE_BYTES", "2.5e3")
    monkeypatch.setenv("BOLNA_EXAMPLE_SECONDS", "2.5")
    assert limit("EXAMPLE_BYTES", 10) == 2500 and isinstance(limit("EXAMPLE_BYTES", 10), int)
    assert limit("EXAMPLE_SECONDS", 10.0) == 2.5


@pytest.mark.parametrize("value", ["", "none", "0", "-5", "nan", "inf"])
def test_an_override_that_is_not_a_positive_number_is_ignored(monkeypatch, value):
    monkeypatch.setenv("BOLNA_EXAMPLE_BYTES", value)
    assert limit("EXAMPLE_BYTES", 10) == 10


@pytest.mark.parametrize("value", ["0.5", "1.9", "1e-5"])
def test_a_fraction_is_ignored_for_a_whole_number_limit(monkeypatch, value):
    monkeypatch.setenv("BOLNA_EXAMPLE_BYTES", value)
    assert limit("EXAMPLE_BYTES", 10) == 10


def test_a_byte_limit_reads_in_mebibytes_only_when_whole():
    assert describe_bytes(2 * 1024 * 1024) == "2 MiB"
    assert describe_bytes(500_000) == "500,000 bytes"


def test_every_refusal_logs_the_shared_prefix_with_the_limit_and_the_size(caplog):
    with caplog.at_level(logging.WARNING, logger="bolna.helpers.limits"):
        log_limit_exceeded("EXAMPLE_BYTES", 10, 25, "example.test")
    assert caplog.messages == [f"{LIMIT_EXCEEDED} EXAMPLE_BYTES: 25 over 10 (example.test)"]
