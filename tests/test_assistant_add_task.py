"""Assistant.add_task must build runnable task configs: a passed transcriber lands in
tools_config, and a text-only task registers no transcriber pipeline. Regressions here
left every shipped example crashing before the first API call."""

from bolna.assistant import Assistant
from bolna.models import ElevenLabsConfig, LlmAgent, Synthesizer, Transcriber


def _llm_agent():
    return LlmAgent(
        agent_type="simple_llm_agent",
        agent_flow_type="streaming",
        llm_config={"provider": "openai", "model": "gpt-4o-mini", "temperature": 0.2},
    )


def _transcriber():
    return Transcriber(provider="deepgram", model="nova-2", stream=True, language="en")


def _synthesizer():
    return Synthesizer(
        provider="elevenlabs",
        provider_config=ElevenLabsConfig(voice="George", voice_id="JBFqnCBsd6RMkjVDRZzb", model="eleven_turbo_v2_5"),
        stream=True,
        audio_format="wav",
    )


def test_passed_transcriber_is_stored_in_tools_config():
    assistant = Assistant(name="audio_agent")
    assistant.add_task(
        task_type="conversation",
        llm_agent=_llm_agent(),
        transcriber=_transcriber(),
        synthesizer=_synthesizer(),
    )
    task = assistant.tasks[0]
    assert task["tools_config"]["transcriber"] is not None
    assert task["tools_config"]["transcriber"]["provider"] == "deepgram"
    assert task["tools_config"]["synthesizer"] is not None
    assert ["transcriber", "llm", "synthesizer"] in task["toolchain"]["pipelines"]


def test_text_only_task_registers_no_transcriber_pipeline():
    assistant = Assistant(name="text_agent")
    assistant.add_task(task_type="conversation", llm_agent=_llm_agent(), enable_textual_input=True)
    task = assistant.tasks[0]
    assert task["tools_config"]["transcriber"] is None
    for pipeline in task["toolchain"]["pipelines"]:
        assert "transcriber" not in pipeline


def test_llm_agent_accepts_dict_llm_config():
    # The shipped examples passed a SimpleLlmAgent object, which models.py rejects.
    agent = _llm_agent()
    assert agent.llm_config.provider == "openai"


def test_text_only_task_marks_assistant_turn_based():
    assistant = Assistant(name="text_agent")
    assistant.add_task(task_type="conversation", llm_agent=_llm_agent(), enable_textual_input=True)
    assert assistant.turn_based_conversation is True


def test_audio_task_with_textual_input_stays_streaming():
    assistant = Assistant(name="mixed_agent")
    assistant.add_task(
        task_type="conversation",
        llm_agent=_llm_agent(),
        transcriber=_transcriber(),
        synthesizer=_synthesizer(),
        enable_textual_input=True,
    )
    assert assistant.turn_based_conversation is False
    assert ["llm"] in assistant.tasks[0]["toolchain"]["pipelines"]


async def test_text_only_assistant_executes_end_to_end(monkeypatch):
    """Smoke test: a text-only Assistant actually runs - prompt fallback, queue
    input, LLM turn - with only a mocked provider call."""
    import asyncio

    from bolna.llms.openai_llm import OpenAiLLM
    from bolna.llms.types import LLMStreamChunk, LatencyData

    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    called = asyncio.Event()
    captured = {}

    async def fake_generate(self, messages, request_json=False, ret_metadata=False, meta_info=None, **kwargs):
        return "{}"

    async def fake_generate_stream(self, messages, synthesize=True, meta_info=None, **kwargs):
        captured["messages"] = list(messages)
        called.set()
        yield LLMStreamChunk(data="Hello from the mocked LLM.", end_of_stream=True, latency=LatencyData())

    monkeypatch.setattr(OpenAiLLM, "generate", fake_generate)
    monkeypatch.setattr(OpenAiLLM, "generate_stream", fake_generate_stream)

    input_queue = asyncio.Queue()
    input_queue.put_nowait({"type": "text", "data": "hi"})

    assistant = Assistant(name="text_only_agent")
    assistant.add_task(
        task_type="conversation",
        llm_agent=_llm_agent(),
        enable_textual_input=True,
        input_queue=input_queue,
    )

    async def consume():
        async for _ in assistant.execute():
            pass

    run_task = asyncio.create_task(consume())
    try:
        await asyncio.wait_for(called.wait(), timeout=15)
    finally:
        run_task.cancel()

    messages = captured["messages"]
    system = next(m for m in messages if m["role"] == "system")
    assert "helpful, friendly voice assistant" in system["content"]
    assert any(m["role"] == "user" and "hi" in str(m["content"]) for m in messages)
