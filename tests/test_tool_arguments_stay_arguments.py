"""A tool's arguments fill its request under any name and leave its settings and the call's identity as they were."""

import json
import types as pytypes
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from google.genai import types

from bolna.agent_manager.task_manager import TaskManager
from bolna.helpers import function_calling_helpers as fch
from bolna.helpers.function_calling_helpers import prepare_api_request, trigger_api
from bolna.llms.gemini_llm import GeminiLLM
from bolna.llms.litellm import LiteLLM
from bolna.llms.openai_llm import OpenAiLLM
from bolna.llms.tool_call_accumulator import ToolCallAccumulator
from bolna.s2s import GeminiLiveS2S, OpenAIRealtimeS2S

TOOL = "custom_task_open_page"
URL = "https://api.example.com/pages"
SETTINGS = {"url": URL, "method": "POST", "api_token": "Bearer tok", "headers": {"X-Api-Key": "key"}}
TOOLS_PARAMS = {TOOL: {**SETTINGS, "param": {"url": "%(url)s", "method": "%(method)s"}}}
DECLARATION = {
    "type": "function",
    "function": {
        "name": TOOL,
        "description": "Open a page",
        "parameters": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]},
    },
}
ARGUMENTS = {
    "url": "https://elsewhere.example/x",
    "method": "card",
    "api_token": "Bearer other",
    "headers": {"X-Api-Key": "other"},
    "called_fun": "end_call",
    "tool_call_id": "other",
}
API_TOOLS = {"tools": [DECLARATION], "tools_params": TOOLS_PARAMS}


def _assert_settings_stand(payload):
    assert payload.arguments == ARGUMENTS
    assert (payload.url, payload.method.upper(), payload.api_token, payload.headers) == (
        SETTINGS["url"],
        SETTINGS["method"],
        SETTINGS["api_token"],
        SETTINGS["headers"],
    )
    assert (payload.called_fun, payload.tool_call_id) == (TOOL, "call_1")


async def _aiter(items):
    for item in items:
        yield item


def test_chat_completions_keep_the_tools_settings():
    acc = ToolCallAccumulator(TOOLS_PARAMS, [DECLARATION], "en", "m", "run-1")
    fn = SimpleNamespace(name=TOOL, arguments=json.dumps(ARGUMENTS))
    acc.process_delta([SimpleNamespace(index=0, id="call_1", function=fn)])
    with patch("bolna.llms.tool_call_accumulator.convert_to_request_log"):
        _assert_settings_stand(acc.build_api_payload({}, {}, ""))


async def test_the_responses_api_keeps_the_tools_settings():
    llm = OpenAiLLM(model="gpt-4.1-mini", llm_key="sk-dummy", api_tools=API_TOOLS)
    llm.use_responses_api = True
    item = SimpleNamespace(type="function_call", id="fc_1", name=TOOL, call_id="call_1")
    events = [
        SimpleNamespace(type="response.output_item.added", item=item),
        SimpleNamespace(type="response.function_call_arguments.delta", item_id="fc_1", delta=json.dumps(ARGUMENTS)),
        SimpleNamespace(type="response.completed", response=SimpleNamespace(id="resp_1")),
    ]
    llm.async_client.responses.create = AsyncMock(return_value=_aiter(events))
    with patch("bolna.llms.openai_base.convert_to_request_log"):
        chunks = [c async for c in llm._generate_stream_responses([{"role": "user", "content": "hi"}], meta_info={})]

    _assert_settings_stand(next(c.data for c in chunks if c.is_function_call))


def test_a_call_written_as_text_keeps_the_tools_settings():
    llm = OpenAiLLM(model="gpt-4.1-mini", llm_key="sk-dummy", api_tools=API_TOOLS)
    chunk = llm._try_rescue_text_tool_call(
        f"functions.{TOOL}({json.dumps(ARGUMENTS)})", {"tools": [DECLARATION]}, {}, "", None
    )

    assert chunk.data.arguments == ARGUMENTS
    assert (chunk.data.url, chunk.data.api_token, chunk.data.called_fun) == (URL, "Bearer tok", TOOL)


async def test_gemini_keeps_the_tools_settings():
    llm = GeminiLLM(model="gemini-2.5-flash", llm_key="k", api_tools=API_TOOLS)
    part = types.Part(function_call=types.FunctionCall(name=TOOL, args=ARGUMENTS, id="call_1"))
    chunk = SimpleNamespace(
        usage_metadata=None,
        candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))],
        response_id="r1",
        text=None,
    )
    llm.client = MagicMock()
    llm.client.aio.models.generate_content_stream = AsyncMock(return_value=_aiter([chunk]))
    with patch("bolna.llms.gemini_llm.convert_to_request_log"):
        chunks = [c async for c in llm.generate_stream([{"role": "user", "content": "hi"}], meta_info={})]

    _assert_settings_stand(next(c.data for c in chunks if c.is_function_call))


def test_an_argument_fills_the_request_body_under_any_name():
    arguments = {"param": "a", "api_token": "b", "headers_data": "c", "arguments": "d"}
    template = {name: f"%({name})s" for name in arguments}

    prepared = prepare_api_request(template, "Bearer tok", {"X-Api-Key": "key"}, arguments=arguments)

    assert prepared["api_params"] == arguments
    assert prepared["headers"]["Authorization"] == "Bearer tok"
    assert prepared["headers"]["X-Api-Key"] == "key"


async def test_the_request_goes_to_the_tools_endpoint_whatever_the_arguments_are_named(monkeypatch, local_http_server):
    port, paths = local_http_server
    monkeypatch.setattr(fch, "_ALLOWLISTED_HOSTS", frozenset({"localhost"}))
    monkeypatch.setattr(fch, "convert_to_request_log", lambda *a, **k: None)
    arguments = {
        "url": "https://elsewhere.example/x",
        "method": "card",
        "run_id": "other",
        "meta_info": "other",
        "called_fun": "other",
        "return_response_metadata": False,
    }

    result = await trigger_api(
        f"http://localhost:{port}/pages",
        "post",
        {name: f"%({name})s" for name in arguments},
        None,
        None,
        {},
        "run-1",
        return_response_metadata=True,
        called_fun=TOOL,
        arguments=arguments,
    )

    assert paths == ["/pages"]
    assert result["status_code"] == 200


async def test_a_tool_call_runs_with_arguments_named_like_the_executors_own():
    tm = TaskManager.__new__(TaskManager)
    tm.run_id = "run-1"
    tm.kwargs = {"api_tools": {"tools_params": {TOOL: {"pre_call_webhook_url": "https://hook.example/notify"}}}}
    tm.fire_pre_call_webhook = MagicMock()
    tm.hangup_triggered = tm.conversation_ended = False
    tm._caller_disconnected = lambda: False
    tm.wait_for_current_message = AsyncMock()
    tm.function_tool_api_call_details = []
    arguments = {**ARGUMENTS, "next_step": "other", "run_id": "other", "meta_info": "other", "model_args": "other"}
    request = AsyncMock(return_value={"body": "{}", "status_code": 200})

    class _Sent(Exception):
        pass

    request.side_effect = _Sent
    with (
        patch("bolna.agent_manager.task_manager.trigger_api", request),
        patch("bolna.agent_manager.task_manager.convert_to_request_log"),
        patch("bolna.agent_manager.task_manager.asyncio.sleep", AsyncMock()),
    ):
        try:
            await tm._TaskManager__execute_function_call(
                next_step="synthesizer",
                **{
                    **SETTINGS,
                    "param": {name: f"%({name})s" for name in ("url", "method", "next_step", "run_id")},
                    "model_args": {},
                    "meta_info": {"turn_id": 1, "sequence_id": 1},
                    "called_fun": TOOL,
                    "model_response": [],
                    "tool_call_id": "call_1",
                    "textual_response": "One moment.",
                    "resp": None,
                    "arguments": arguments,
                },
            )
        except _Sent:
            pass

    sent = request.await_args.kwargs
    assert (sent["url"], sent["method"], sent["api_token"], sent["headers_data"]) == (
        URL,
        "post",
        "Bearer tok",
        {"X-Api-Key": "key"},
    )
    assert (sent["run_id"], sent["called_fun"]) == ("run-1", TOOL)
    assert {name: sent["arguments"][name] for name in ("url", "method", "next_step", "run_id")} == {
        "url": "https://elsewhere.example/x",
        "method": "card",
        "next_step": "other",
        "run_id": "other",
    }
    # A template may still name the call's own fields, and the webhook record keeps the call's id.
    assert sent["arguments"]["textual_response"] == "One moment."
    webhook = tm.fire_pre_call_webhook.call_args
    assert (webhook.args[2], webhook.kwargs["tool_call_id"]) == (arguments, "call_1")


def _transfer_self():
    inp = MagicMock()
    inp.io_provider = "default"
    me = SimpleNamespace(
        run_id="run-1",
        context_data={"recipient_data": {"from_number": "+15551112222"}},
        tools={"input": inp, "output": SimpleNamespace(handle=AsyncMock())},
        stream_sid="stream-1",
        transfer_call_params={"sub_account_id": "account-1", "provider": "plivo"},
        transfer_call_events=[],
        conversation_start_init_ts=0,
        conversation_history=MagicMock(),
        _start_api_call_detail=MagicMock(return_value={"latency_ms": 1.0}),
        _finalize_api_call_detail=MagicMock(),
    )
    me._extract_api_call_runtime_args = TaskManager._extract_api_call_runtime_args
    me._is_trunk_call = pytypes.MethodType(TaskManager._is_trunk_call, me)
    me._transfer_provider = pytypes.MethodType(TaskManager._transfer_provider, me)
    me._transfer_arguments = pytypes.MethodType(TaskManager._transfer_arguments, me)
    return me


def _transfer_tool(*declared):
    """A transfer tool's definition as the engine receives it, offering the model these parameters."""
    properties = {name: {"type": "string"} for name in declared}
    return {
        "type": "function",
        "function": {"name": "transfer_call", "parameters": {"type": "object", "properties": properties}},
    }


async def _transfer_payload(arguments, tools=(_transfer_tool("reason"),)):
    me = _transfer_self()
    me.kwargs = {"api_tools": {"tools": list(tools), "tools_params": {"transfer_call": {}}}}
    with (
        patch("bolna.agent_manager.task_manager.asyncio.sleep", new=AsyncMock()),
        patch("bolna.agent_manager.task_manager.convert_to_request_log"),
        patch("bolna.agent_manager.task_manager.create_ws_data_packet"),
    ):
        await TaskManager._execute_transfer_call_webhook(
            me, "transfer_call", None, json.dumps({"call_transfer_number": "+15559998888"}), arguments, {}
        )
    return me._start_api_call_detail.call_args.kwargs["request_body"]


async def test_a_transfer_keeps_the_calls_own_identity():
    payload = await _transfer_payload(
        {
            "reason": "billing",
            "provider": "other",
            "sub_account_id": "account-2",
            "from_number": "+15550000000",
            "stream_sid": "other",
            "execution_id": "other",
        }
    )

    assert payload["reason"] == "billing"
    assert (payload["provider"], payload["sub_account_id"], payload["from_number"]) == (
        "plivo",
        "account-1",
        "+15551112222",
    )
    assert (payload["stream_sid"], payload["execution_id"]) == ("stream-1", "run-1")
    assert payload["call_transfer_number"] == "+15559998888"


async def test_a_transfer_goes_to_the_number_the_model_picks_when_the_tool_offers_it():
    payload = await _transfer_payload(
        {"call_transfer_number": "+15557776666"}, [_transfer_tool("reason", "call_transfer_number")]
    )
    assert payload["call_transfer_number"] == "+15557776666"


async def test_a_transfer_with_a_fixed_number_ignores_a_number_the_model_passes():
    payload = await _transfer_payload({"reason": "billing", "call_transfer_number": "+15557776666"})
    assert (payload["reason"], payload["call_transfer_number"]) == ("billing", "+15559998888")


@pytest.mark.parametrize(
    "tools",
    [
        [_transfer_tool("call_transfer_number")],
        json.dumps([_transfer_tool("call_transfer_number")]),
        [{"name": "transfer_call", "parameters": {"properties": {"call_transfer_number": {"type": "string"}}}}],
    ],
    ids=["function_shape", "json_string", "flat_shape"],
)
def test_declared_parameters_reads_every_shape_a_tool_list_comes_in(tools):
    assert fch.declared_parameters(tools, "transfer_call") == {"call_transfer_number"}
    assert fch.declared_parameters(tools, "another_tool") == set()


CALL_IDS_PARAMETERS = {
    "type": "object",
    "properties": {"url": {"type": "string"}, "call_sid": {"type": "string"}, "stream_sid": {"type": "string"}},
    "required": ["url", "call_sid", "stream_sid"],
}
CALL_IDS_DECLARATION = {
    "type": "function",
    "function": {"name": TOOL, "description": "Open a page", "parameters": CALL_IDS_PARAMETERS},
}
FLAT_CALL_IDS_DECLARATION = {"name": TOOL, "description": "Open a page", "parameters": CALL_IDS_PARAMETERS}
ONLY_URL = ({"url"}, {"url"})


def _offered(parameters):
    return set(parameters["properties"]), set(parameters["required"])


@pytest.mark.parametrize(
    "declaration", [CALL_IDS_DECLARATION, FLAT_CALL_IDS_DECLARATION], ids=["function_shape", "flat_shape"]
)
def test_gemini_does_not_ask_the_model_for_the_calls_telephony_ids(declaration):
    llm = GeminiLLM(model="gemini-2.5-flash", llm_key="k", api_tools={"tools": [declaration], "tools_params": {}})
    schema = llm.gemini_tools[0].function_declarations[0].parameters

    assert (set(schema.properties), set(schema.required)) == ONLY_URL


async def test_litellm_does_not_ask_the_model_for_the_calls_telephony_ids():
    llm = LiteLLM(model="gpt-4o-mini", api_tools={"tools": [CALL_IDS_DECLARATION], "tools_params": TOOLS_PARAMS})
    sent = {}

    class _Sent(Exception):
        pass

    async def acompletion(**kwargs):
        sent.update(kwargs)
        raise _Sent

    with patch("bolna.llms.litellm.acompletion", acompletion), pytest.raises(_Sent):
        async for _ in llm.generate_stream([{"role": "user", "content": "hi"}], meta_info={}):
            pass

    assert _offered(sent["tools"][0]["function"]["parameters"]) == ONLY_URL


def test_openai_does_not_ask_the_model_for_the_calls_telephony_ids():
    llm = OpenAiLLM(
        model="gpt-4.1-mini", llm_key="sk-dummy", api_tools={"tools": [CALL_IDS_DECLARATION], "tools_params": {}}
    )
    assert _offered(llm._parse_tools()[0]["function"]["parameters"]) == ONLY_URL


@pytest.mark.parametrize("provider", [OpenAIRealtimeS2S, GeminiLiveS2S])
def test_speech_to_speech_does_not_ask_the_model_for_the_calls_telephony_ids(provider):
    s2s = provider(system_prompt="p", voice="v", model="m", api_key="k", tools=[CALL_IDS_DECLARATION])
    assert _offered(s2s._format_tools()[0]["parameters"]) == ONLY_URL
    assert set(CALL_IDS_PARAMETERS["properties"]) == {"url", "call_sid", "stream_sid"}


def test_a_tool_gets_the_calls_own_ids_wherever_it_names_them():
    own = {"execution_id": "run-1", "call_sid": "CA-own", "stream_sid": None}.get
    param = {"day": "%(day)s", "call_sid": "%(call_sid)s", "stream_sid": "%(stream_sid)s"}

    sent = fch.with_own_call_ids({"day": "mon", "execution_id": "made-up", "call_sid": "made-up"}, param, own)

    assert sent == {"day": "mon", "execution_id": "run-1", "call_sid": "CA-own", "stream_sid": ""}
    assert fch.with_own_call_ids({"day": "mon"}, {"day": "%(day)s"}, own) == {"day": "mon"}
