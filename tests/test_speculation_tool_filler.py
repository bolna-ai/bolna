"""A post-switch speculative reply that turns into a tool call aborts, so the normal follow-up runs the tool.

Providers send a tool's filler, and any text spoken before the call, as end-of-stream chunks ahead of the call
itself. Speculation must read past them: keeping that text as the whole reply would leave the tool unrun.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from google.genai import types

from bolna.agent_manager.task_manager import TaskManager
from bolna.agent_types.contextual_conversational_agent import StreamingContextualAgent
from bolna.helpers.conversation_history import ConversationHistory
from bolna.llms.gemini_llm import GeminiLLM
from tests.test_pre_call_message_after_empty_content import azure_llm, client, openai_llm, sse, tool_call_delta

USER = "Can you check my order status?"
WITH_FILLER = "custom_task_check_order"
NO_FILLER = "custom_task_fetch_details"
TOOLS_PARAMS = {
    WITH_FILLER: {
        "url": "https://example.test/tools",
        "method": "POST",
        "param": {},
        "pre_call_message": {"en": "Let me check that for you", "hi": "मैं अभी चेक करती हूं"},
    },
    NO_FILLER: {
        "url": "https://example.test/tools",
        "method": "POST",
        "param": {},
        "pre_call_message": {"en": "", "hi": ""},
    },
}
DECLARATIONS = [
    {
        "type": "function",
        "function": {"name": name, "description": name, "parameters": {"type": "object", "properties": {}}},
    }
    for name in TOOLS_PARAMS
]
PROVIDERS = pytest.mark.parametrize("make_llm", [openai_llm, azure_llm], ids=["openai", "azure"])


async def _aiter(items):
    for item in items:
        yield item


def _chunk(parts=(), text=None):
    return SimpleNamespace(
        usage_metadata=None,
        candidates=[SimpleNamespace(content=SimpleNamespace(parts=list(parts)))],
        response_id="r1",
        text=text,
    )


def _call(name):
    return _chunk(parts=[types.Part(function_call=types.FunctionCall(name=name, args={}, id="call_1"))])


def _gemini(stream_chunks):
    llm = GeminiLLM(
        model="gemini-2.5-flash",
        llm_key="k",
        language="hi",
        api_tools={"tools": DECLARATIONS, "tools_params": TOOLS_PARAMS},
    )
    llm.client = MagicMock()
    llm.client.aio.models.generate_content_stream = AsyncMock(return_value=_aiter(stream_chunks))
    return llm


def _streaming(make_llm, events):
    llm = make_llm()
    llm.async_client = client(events + [sse(finish_reason="tool_calls"), b"data: [DONE]\n\n"])
    return llm


async def _speculate(llm):
    tm = MagicMock()
    history = ConversationHistory(initial_history=[{"role": "system", "content": "base prompt"}])
    history.append_user(USER)
    tm.conversation_history = history
    tm.multilingual_prompts = {"en": "English prompt", "hi": "Hindi prompt"}
    tm._TaskManager__language_directive = TaskManager._TaskManager__language_directive.__get__(tm, TaskManager)
    tm.task_config = {"tools_config": {}}
    tm.prompt_transcript_due = TaskManager.prompt_transcript_due.__get__(tm, TaskManager)
    tm.tools = {"llm_agent": StreamingContextualAgent(llm)}
    speculate = TaskManager._TaskManager__speculative_followup_text.__get__(tm, TaskManager)
    with (
        patch("bolna.llms.gemini_llm.convert_to_request_log"),
        patch("bolna.llms.tool_call_accumulator.convert_to_request_log"),
    ):
        return await speculate("en", USER, USER)


async def test_a_tool_call_with_a_filler_aborts_speculation():
    assert await _speculate(_gemini([_call(WITH_FILLER)])) == ("", None)


async def test_a_tool_call_without_a_filler_aborts_speculation():
    assert await _speculate(_gemini([_call(NO_FILLER)])) == ("", None)


@PROVIDERS
async def test_text_before_a_tool_call_aborts_speculation(make_llm):
    events = [sse({"content": "Sure, let me check that for you."}), sse(tool_call_delta())]
    assert await _speculate(_streaming(make_llm, events)) == ("", None)


@PROVIDERS
async def test_text_before_a_dropped_tool_call_is_kept_once(make_llm):
    unknown = {"index": 0, "id": "call-1", "type": "function", "function": {"name": "unknown", "arguments": "{}"}}
    events = [sse({"content": "Sure, let me check that for you."}), sse({"tool_calls": [unknown]})]
    text, _ = await _speculate(_streaming(make_llm, events))
    assert text == "Sure, let me check that for you."


async def test_a_plain_reply_is_kept():
    text, capture = await _speculate(_gemini([_chunk(text="Sure, here are the details.")]))
    assert text == "Sure, here are the details."
    assert capture is not None
