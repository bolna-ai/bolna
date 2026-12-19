"""A forced tool call that a custom endpoint sends back as text runs as the call and is never spoken.

Under a named tool_choice, a self-hosted Gemma can pad the call's JSON with whitespace until max_tokens;
the server then cannot read the cut-off JSON as a call and streams it back as content.
"""

import copy
import json
from unittest.mock import AsyncMock, patch

import pytest

from bolna.agent_manager.task_manager import TaskManager
from bolna.helpers.function_calling_helpers import prepare_api_request
from bolna.llms import OpenAiLLM
from tests.test_schema_forced_tool_call import MSGS, Backend, sse

FETCH = "custom_task_fetch_order"
ORDER = "#100200300400"
FETCH_TOOL = {
    "type": "function",
    "function": {
        "name": FETCH,
        "description": "Fetch an order.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string"},
                "execution_id": {"type": "string"},
                "function_name": {"type": "string"},
            },
        },
    },
}
API_TOOLS = {"tools": [FETCH_TOOL], "tools_params": {FETCH: {"url": "https://tool.test/order", "method": "POST"}}}
# The arguments, then whitespace until the token cap.
PADDED = f'{{\n  "order_id": "{ORDER}",\n  "execution_id": "call_123"' + "\n  " * 180


def reply(text, finish_reason, piece=None):
    pieces = [text[i : i + piece] for i in range(0, len(text), piece)] if piece else [text]
    return (
        [sse({"role": "assistant", "content": ""})]
        + [sse({"content": p}) for p in pieces]
        + [sse(finish_reason=finish_reason)]
    )


async def forced_turn(events, tool=FETCH_TOOL):
    api_tools = {**API_TOOLS, "tools": [tool]}
    llm = OpenAiLLM(model="gemma4", llm_key="k", base_url="https://llm.test/v1", provider="custom", api_tools=api_tools)
    llm._base_url_validated = True
    llm.async_client = Backend(events).client()
    chunks = [
        c
        async for c in llm.generate_stream(
            MSGS,
            meta_info={"sequence_id": 1},
            tool_choice={"type": "function", "function": {"name": FETCH}},
            tools=[tool],
        )
    ]
    calls = [(c.data.called_fun, c.data.arguments.get("order_id")) for c in chunks if c.is_function_call]
    spoken = "".join(c.data for c in chunks if isinstance(c.data, str) and not c.function_name)
    return calls, spoken


@pytest.mark.parametrize("piece", [None, 7])
async def test_a_padded_call_cut_at_the_token_cap_runs_and_is_not_spoken(piece):
    calls, spoken = await forced_turn(reply(PADDED, "length", piece))

    assert calls == [(FETCH, ORDER)]
    assert not spoken.strip()


async def test_a_whole_call_written_as_text_runs_with_its_arguments():
    text = f'{{"order_id": "{ORDER}", "execution_id": "call_123", "function_name": "{FETCH}"}}'

    calls, spoken = await forced_turn(reply(text, "stop"))

    assert calls == [(FETCH, ORDER)]
    assert not spoken.strip()


@pytest.mark.parametrize("order_id", ["1) urgent", "a}b", 'say "hi" {'])
async def test_brackets_inside_an_argument_do_not_end_the_call_early(order_id):
    text = f'{{"order_id": {json.dumps(order_id)}, "execution_id": "call_123"}}'

    calls, spoken = await forced_turn(reply(text, "stop"))

    assert calls == [(FETCH, order_id)]
    assert not spoken.strip()


@pytest.mark.parametrize("key", ["arguments", "parameters"])
async def test_a_call_wrapped_with_its_name_runs_with_the_inner_arguments(key):
    text = f'{{"name": "{FETCH}", "{key}": {{"order_id": "{ORDER}"}}}}'

    calls, spoken = await forced_turn(reply(text, "stop"))

    assert calls == [(FETCH, ORDER)]
    assert not spoken.strip()


async def test_a_call_cut_off_before_a_required_argument_is_dropped_not_spoken():
    tool = copy.deepcopy(FETCH_TOOL)
    tool["function"]["parameters"]["required"] = ["order_id"]

    calls, spoken = await forced_turn(reply('{\n  "execution_id": "call_123"' + "\n  " * 50, "length"), tool)

    assert calls == []
    assert not spoken.strip()


@pytest.mark.parametrize(
    "text", ['{\n  "order_id": "#1002', "{" + "\n  " * 180], ids=["cut_inside_a_value", "only_padding"]
)
async def test_a_call_with_no_whole_argument_is_dropped_not_spoken(text):
    calls, spoken = await forced_turn(reply(text, "length"))

    assert calls == []
    assert not spoken.strip()


async def test_a_spoken_reply_on_a_forced_turn_is_still_spoken():
    calls, spoken = await forced_turn(reply("Sure, let me check that for you.", "stop"))

    assert calls == []
    assert spoken.strip() == "Sure, let me check that for you."


class _Sent(Exception):
    pass


@pytest.mark.parametrize("model_args", [{}, {"execution_id": "call_123"}], ids=["cut_before_it", "made_up"])
async def test_the_tool_request_carries_the_calls_own_execution_id(model_args):
    tm = TaskManager.__new__(TaskManager)
    tm.run_id = "run-1"
    tm.kwargs = {}
    tm.hangup_triggered = tm.conversation_ended = False
    tm._caller_disconnected = lambda: False
    tm.wait_for_current_message = AsyncMock()
    tm.function_tool_api_call_details = []
    sent = {}

    async def trigger_api(url, method, param, api_token, headers_data, meta_info, run_id, **kwargs):
        kwargs = {k: v for k, v in kwargs.items() if k not in ("return_response_metadata", "called_fun")}
        sent.update(prepare_api_request(param, api_token, headers_data, **kwargs)["api_params"])
        raise _Sent

    with (
        patch("bolna.agent_manager.task_manager.trigger_api", trigger_api),
        patch("bolna.agent_manager.task_manager.convert_to_request_log"),
        pytest.raises(_Sent),
    ):
        await tm._TaskManager__execute_function_call(
            url="https://tool.test/order",
            method="POST",
            param={"order_id": "%(order_id)s", "execution_id": "%(execution_id)s", "function_name": "fetch_order"},
            api_token=None,
            headers=None,
            model_args={},
            meta_info={"turn_id": 1, "sequence_id": 1},
            next_step="synthesizer",
            called_fun=FETCH,
            model_response=[],
            tool_call_id="rescued_x",
            textual_response=None,
            arguments={"order_id": ORDER, **model_args},
        )

    assert sent == {"order_id": ORDER, "execution_id": "run-1", "function_name": "fetch_order"}
