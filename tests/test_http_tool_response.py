import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from bolna.agent_manager import task_manager
from bolna.helpers import function_calling_helpers
from bolna.helpers.conversation_history import ConversationHistory
from bolna.llms.types import FunctionCallPayload, LLMStreamChunk


def _http_tool_manager(monkeypatch, status, body, content_type, error):
    http_requests = []

    class Response:
        def __init__(self, url):
            self.status = status
            self.headers = {"Content-Type": content_type} if content_type else {}
            self.url = url

        async def __aenter__(self):
            if error and len(http_requests) == 1:
                raise error()
            return self

        async def __aexit__(self, *exc_info):
            return False

        async def text(self):
            return body

    class Session:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc_info):
            return False

        def post(self, url, **kwargs):
            http_requests.append(url)
            return Response(url)

    monkeypatch.setattr(function_calling_helpers.aiohttp, "ClientSession", Session)
    monkeypatch.setattr(function_calling_helpers, "validate_outbound_url", AsyncMock())
    monkeypatch.setattr(function_calling_helpers, "outbound_connector", lambda url: None)
    monkeypatch.setattr(function_calling_helpers, "convert_to_request_log", lambda *args, **kwargs: None)
    monkeypatch.setattr(task_manager, "convert_to_request_log", lambda *args, **kwargs: None)

    manager = task_manager.TaskManager.__new__(task_manager.TaskManager)
    manager.run_id = "run-1"
    manager.task_config = {"task_type": "conversation", "tools_config": {}}
    manager.kwargs = {}
    manager.tools = {"input": SimpleNamespace(input_stream_ended=False)}
    manager.hangup_triggered = manager.conversation_ended = False
    manager._turn_audio_flushed = asyncio.Event()
    manager._turn_audio_flushed.set()
    manager.mark_event_meta_data = SimpleNamespace(mark_event_meta_data={})
    manager.function_tool_api_call_details = []
    manager.conversation_config = {"check_if_user_online": True}
    manager.check_if_user_online = True
    manager.conversation_history = ConversationHistory()
    manager.conversation_history.append_assistant(None, turn_id=1, response_uid="response-1")
    manager._pending_user_input = None
    manager._response_turn_id = 1
    manager.interruption_manager = SimpleNamespace(get_next_sequence_id=lambda: 2)
    manager.llm_config = {"model": "test"}
    manager.llm_latencies = SimpleNamespace(turn_latencies=[])
    manager.conversation_start_init_ts = 0
    return manager, http_requests


def _tool_call(tool_name, call_id, meta_info):
    return FunctionCallPayload(
        url="https://booking.example.invalid/api",
        method="POST",
        param={"slot": "3pm"},
        meta_info=meta_info,
        called_fun=tool_name,
        model_response=[{"id": call_id, "type": "function", "function": {"name": tool_name, "arguments": "{}"}}],
        tool_call_id=call_id,
    )


async def _dispatch_tool_call(manager, tool_call):
    manager.execute_function_call_task = asyncio.create_task(
        manager._TaskManager__execute_function_call(next_step="synthesizer", **tool_call.model_dump())
    )
    await manager.execute_function_call_task


@pytest.mark.parametrize(
    ("tool_name", "status", "body", "content_type", "error", "expected"),
    [
        pytest.param(
            "book_appointment",
            200,
            '{"id":"booking-1"}',
            "application/json",
            None,
            '{"id":"booking-1"}',
            id="booking-id",
        ),
        pytest.param(
            "book_appointment",
            204,
            "",
            None,
            None,
            "API request succeeded (HTTP 204) and returned no content.",
            id="empty-204",
        ),
        pytest.param(
            "book_appointment",
            502,
            "Bad Gateway",
            "text/plain",
            None,
            "API request returned HTTP 502: Bad Gateway",
            id="plain-text-502",
        ),
        pytest.param(
            "book_appointment",
            None,
            "",
            None,
            asyncio.TimeoutError,
            "The booking outcome is unknown because the API request did not complete. Do not retry automatically.",
            id="timeout",
        ),
        pytest.param(
            "book_appointment",
            None,
            "",
            None,
            ConnectionError,
            "The booking outcome is unknown because the API request did not complete. Do not retry automatically.",
            id="connection-error",
        ),
        pytest.param(
            "check_availability_of_slots",
            200,
            '{"available":false}',
            "application/json",
            None,
            '{"available":false}',
            id="negative-availability",
        ),
        *(
            pytest.param("book_appointment", 200, payload, "application/json", None, payload, id=case)
            for case, payload in [
                ("malformed-json", '{"id":'),
                ("boolean", "true"),
                ("null", "null"),
                ("number", "42"),
                ("string", '"pending"'),
                ("empty-object", "{}"),
                ("empty-array", "[]"),
                ("nested-object", '{"booking":{"id":"booking-1"}}'),
            ]
        ),
        pytest.param(
            "check_availability_of_slots",
            200,
            '{"slots":[]}',
            "application/json",
            None,
            '{"slots":[]}',
            id="empty-slots",
        ),
        pytest.param(
            "custom_tool",
            502,
            "Bad Gateway",
            "text/plain",
            None,
            "Bad Gateway",
            id="generic-response-contract",
        ),
        pytest.param(
            "book_appointment",
            200,
            '{"error":"no_available_users_found_error"}',
            "application/json",
            None,
            "Sorry, the host isn't available at this time. Are you available at any other time?",
            id="existing-host-unavailable",
        ),
        pytest.param(
            "book_appointment",
            409,
            '{"error":"no_available_users_found_error"}',
            "application/json",
            None,
            "Sorry, the host isn't available at this time. Are you available at any other time?",
            id="existing-host-unavailable-409",
        ),
    ],
)
async def test_http_tool_result_reaches_followup(monkeypatch, tool_name, status, body, content_type, error, expected):
    manager, http_requests = _http_tool_manager(monkeypatch, status, body, content_type, error)
    followup = AsyncMock()
    manager._TaskManager__do_llm_generation = followup
    tool_call = _tool_call(tool_name, "call-1", {"turn_id": 1, "response_uid": "response-1"})

    await _dispatch_tool_call(manager, tool_call)

    assert http_requests == [tool_call.url]
    followup.assert_awaited_once()
    history = followup.await_args.args[0]
    assert history[-2]["tool_calls"] == tool_call.model_response
    assert history[-1] == {"role": "tool", "tool_call_id": "call-1", "content": expected}
    assert manager.check_if_user_online
    assert manager.execute_function_call_task is None


async def test_booking_timeout_does_not_repeat_the_post_in_followup(monkeypatch):
    manager, http_requests = _http_tool_manager(
        monkeypatch, 200, '{"id":"booking-2"}', "application/json", asyncio.TimeoutError
    )
    manager.stream = True
    manager.turn_based_conversation = False
    manager.language = "en"
    manager.language_detector = SimpleNamespace(dominant_language=None)
    manager.task_id = 0
    manager._pending_assistant_history = {}
    manager._sent_audio_sequences = set()
    manager._handle_llm_output = AsyncMock()
    manager.tools["input"].reset_response_heard_by_user = lambda: None
    tool_name = "book_appointment"
    generations = []

    async def generate(messages, synthesize, meta_info):
        generations.append(messages)
        if len(generations) == 1:
            assert "booking outcome is unknown" in messages[-1]["content"]
            yield LLMStreamChunk(
                data=_tool_call(tool_name, "call-2", meta_info),
                is_function_call=True,
                function_name=tool_name,
            )
        else:
            yield LLMStreamChunk(data="Your booking is confirmed.", end_of_stream=True)

    manager.tools["llm_agent"] = SimpleNamespace(generate=generate)
    original_call = _tool_call(tool_name, "call-1", {"turn_id": 1, "response_uid": "response-1"})

    await _dispatch_tool_call(manager, original_call)

    assert http_requests == [original_call.url]
    assert len(generations) == 1
    manager._handle_llm_output.assert_awaited_once()
    _, spoken, _, meta_info = manager._handle_llm_output.await_args.args
    assert "couldn't confirm" in spoken
    assert meta_info["end_of_llm_stream"]
    assert [
        message["tool_call_id"] for message in manager.conversation_history.messages if message["role"] == "tool"
    ] == [
        "call-1",
        "call-2",
    ]
    assert manager.check_if_user_online
    assert manager.execute_function_call_task is None

    # A new caller turn gets fresh metadata and can request a booking.
    manager._TaskManager__do_llm_generation = AsyncMock()
    new_call = _tool_call(tool_name, "call-3", {"turn_id": 3, "response_uid": "response-3"})
    await _dispatch_tool_call(manager, new_call)
    assert http_requests == [original_call.url, new_call.url]
