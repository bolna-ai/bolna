"""Tool and LLM config must never be interpolated into a log line: the log store keeps whatever they print.

The offending objects (FunctionCallPayload, APIParams, a tools_params entry, litellm model_args)
all carry an api_token, auth headers or a BYOK api_key next to the fields worth logging.
"""

import ast
import asyncio
import json
from pathlib import Path

import pytest

from bolna.helpers import function_calling_helpers as fch
from bolna.helpers.function_calling_helpers import field_names, header_names, redact_urls, redacted_url, tool_names
from bolna.llms.types import FunctionCallPayload

TOKEN = "super-secret-tool-token"
SECRET_URL = "https://user:SECRET@tool.example/book?api_key=SECRET"
AUTH_HEADER = "Bearer super-secret-header"

BOLNA = Path(__file__).resolve().parent.parent / "bolna"

# Each of these interpolated a whole tool or LLM config, so an api_token, an auth header or a
# BYOK api_key went to stderr. Reintroducing any of them puts a customer credential in the log store.
FORBIDDEN = (
    "Triggering function call for {data}",
    "API Tools {self.custom_tools}",
    "Function dict {self.api_params}",
    "func_dict {func_conf}",
    "Request to litellm {model_args}",
    "{get_url}, {headers}",
    "{url}, {headers}",
    # The built GET url appends the query string, so a query-param-auth tool writes its key.
    ", get_url",
    # Each of these interpolated what a caller said, a customer's variables or a customer server's reply.
    'header_keys=%s", request_body',
    'header_keys=%s", api_params',
    "webhook post request {payload}",
    "{await read_response_text(response)}",
    ", {payload}, ",
    "): {response_text}",
    "transfer: {response_text}",
    "{self.prompt_map}",
    "{self.system_prompt}",
    "{self.input_parameters}",
    "WEBHOOK {extraction_details}",
    "Starting LLM Agent {messages}",
    "conversation {payload}",
    "metadata = {init_meta_data}",
    "{self.context_data}",
    "args={args}",
    "LLM task {messages}",
    "Gotten response {resp}",
)


def _payload():
    return FunctionCallPayload(
        url="https://tool.example/book",
        method="post",
        api_token=TOKEN,
        headers={"Authorization": AUTH_HEADER},
        model_args={"api_key": "byok-key", "messages": [{"role": "user", "content": "hi"}]},
        meta_info={"run_id": "r1", "sequence_id": 4, "turn_id": 2},
        called_fun="book_slot",
        arguments={"slot": "3pm", "customer_name": "Asha"},
    )


def _logger_calls(source):
    """Each logger call in a file as (line, text), however many lines the call spans."""
    lines = source.splitlines()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            logger = node.func.value
            if "logger" in (getattr(logger, "id", None), getattr(logger, "attr", None)):
                yield node.lineno, "\n".join(lines[node.lineno - 1 : node.end_lineno])


def test_no_log_line_interpolates_a_whole_tool_or_llm_config():
    offenders = []
    for path in sorted(BOLNA.rglob("*.py")):
        for lineno, call in _logger_calls(path.read_text()):
            offenders += [
                "%s:%d %s" % (path.relative_to(BOLNA.parent), lineno, bad) for bad in FORBIDDEN if bad in call
            ]
    assert offenders == []


def test_arguments_hold_only_what_the_model_passed():
    # what the function-call log line prints in place of the payload
    assert _payload().arguments == {"slot": "3pm", "customer_name": "Asha"}


def test_header_names_keeps_the_keys_and_drops_the_values():
    assert header_names({"Authorization": AUTH_HEADER, "X-Api-Key": TOKEN}) == ["Authorization", "X-Api-Key"]
    assert header_names(None) == []


def test_field_names_keeps_the_keys_and_drops_the_values():
    assert field_names({"phone": "+910000000000", "amount": 4}) == ["amount", "phone"]
    assert field_names(None) == "NoneType"
    assert field_names("a caller's words") == "str"


def test_tool_names_keeps_the_names_and_drops_each_tool_config():
    custom_tools = {
        "tools": [{"type": "function", "function": {"name": "book_slot"}}],
        "tools_params": {"book_slot": {"url": "https://x", "api_token": TOKEN, "headers": {"A": AUTH_HEADER}}},
    }
    assert tool_names(custom_tools) == ["book_slot"]
    assert tool_names(None) == []


def test_redacted_url_keeps_the_endpoint_and_drops_query_values():
    # a query-param-auth tool carries its key in the configured url
    assert redacted_url("https://tool.example/book?api_key=SECRET&version=2", keep_path=True) == (
        "https://tool.example/book?redacted=api_key,version"
    )
    assert redacted_url("https://tool.example/book", keep_path=True) == "https://tool.example/book"
    assert redacted_url(None) is None


def test_redacted_url_drops_a_password_in_the_address():
    assert redacted_url("https://user:SECRET@tool.example/book", keep_path=True) == "https://tool.example/book"
    assert redacted_url("https://user:SECRET@tool.example:8443/book?k=SECRET", keep_path=True) == (
        "https://tool.example:8443/book?redacted=k"
    )


# A Slack incoming webhook or a Make scenario URL carries its key in the path.
PATH_SECRET_URL = "https://user:SECRET@hooks.chat.example:8443/services/T0/PATH-SECRET?k=SECRET"


def test_redacted_url_keeps_only_the_host_for_our_logs():
    assert redacted_url(PATH_SECRET_URL) == "https://hooks.chat.example:8443/...?redacted=k"
    assert redacted_url("https://hooks.chat.example/PATH-SECRET") == "https://hooks.chat.example/..."
    assert redacted_url("https://tool.example/") == "https://tool.example/"
    assert redact_urls(f"failed, url='{PATH_SECRET_URL}'") == (
        "failed, url='https://hooks.chat.example:8443/...?redacted=k'"
    )
    assert "PATH-SECRET" not in redacted_url("https://[hooks.chat.example]/PATH-SECRET")


def test_redact_urls_cleans_every_url_quoted_in_an_error():
    error = "404, message='Not Found', url='https://tool.example/book?api_key=SECRET' via wss://user:SECRET@x.example/s"
    assert redact_urls(error, keep_path=True) == (
        "404, message='Not Found', url='https://tool.example/book?redacted=api_key' via wss://x.example/s"
    )
    assert redact_urls("Cannot connect to host tool.example:443") == "Cannot connect to host tool.example:443"


@pytest.mark.parametrize(
    "error, cleaned",
    [
        ("url='http://[2001:db8::1]:8080/api?key=SECRET'", "url='http://[2001:db8::1]:8080/api?redacted=key'"),
        ("at HTTPS://tool.example/x?f=(a)&token=SECRET now", "at https://tool.example/x?redacted=f,token now"),
        ("see (https://tool.example/book) and retry", "see (https://tool.example/book) and retry"),
    ],
    ids=["ipv6_host", "bracket_in_query", "no_query"],
)
def test_redact_urls_reads_a_url_to_its_end(error, cleaned):
    assert redact_urls(error, keep_path=True) == cleaned


@pytest.mark.parametrize(
    "url", ["https://[tool.example]/x?k=SECRET", "http://user:SECRET@[::1/x", "https://a]/x?k=SECRET"]
)
def test_a_url_that_does_not_parse_is_still_redacted(url):
    assert "SECRET" not in redacted_url(url) + redact_urls(f"failed: {url}")


async def test_a_tool_url_that_does_not_parse_is_refused_not_raised(monkeypatch):
    monkeypatch.setattr(fch, "convert_to_request_log", lambda *a, **k: None)

    result = await fch.trigger_api("https://[tool.example]/x?k=SECRET", "get", None, None, None, {}, "run-1")

    assert str(result).startswith("ERROR CALLING API") and "SECRET" not in str(result)


@pytest.mark.parametrize(
    "failure",
    [asyncio.TimeoutError(), RuntimeError(f"bad response, url='{SECRET_URL}'")],
    ids=["timeout", "client_error"],
)
async def test_a_failed_tool_request_tells_the_model_nothing_of_the_urls_secrets(monkeypatch, failure):
    rows = []

    async def fail(url):
        raise failure

    monkeypatch.setattr(fch, "validate_outbound_url", fail)
    monkeypatch.setattr(fch, "convert_to_request_log", lambda message, *a, **k: rows.append(message))

    result = await fch.trigger_api(SECRET_URL, "get", None, None, None, {}, "run-1", return_response_metadata=True)

    assert result["body"].startswith("ERROR CALLING API")
    assert "SECRET" not in json.dumps(result) + json.dumps(rows)


@pytest.mark.parametrize(
    "failure",
    [asyncio.TimeoutError(), fch.SSRFError("blocked"), RuntimeError(f"bad response, url='{PATH_SECRET_URL}'")],
    ids=["timeout", "blocked", "client_error"],
)
async def test_a_failed_tool_request_keeps_the_path_in_the_request_log_only(monkeypatch, caplog, failure):
    rows = []

    async def fail(url):
        raise failure

    monkeypatch.setattr(fch, "validate_outbound_url", fail)
    monkeypatch.setattr(fch, "convert_to_request_log", lambda message, *a, **k: rows.append(message))

    with caplog.at_level("DEBUG"):
        await fch.trigger_api(PATH_SECRET_URL, "get", None, None, None, {}, "run-1")

    # the customer reads the request log to see which of their endpoints failed
    assert "/services/T0/PATH-SECRET" in json.dumps(rows)
    assert "PATH-SECRET" not in caplog.text


def test_the_gladia_session_url_is_not_logged():
    source = (BOLNA / "transcriber" / "gladia_transcriber.py").read_text()
    assert not [line for line in source.splitlines() if "logger." in line and "gladia_ws_url" in line]
