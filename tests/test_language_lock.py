"""A language-locked call stays in one language for the whole call.

No detector tap, no switch judge, no switch_language tool, and the main LLM carries a standing note to reply only in
the locked language even when the caller speaks another one or asks to switch. The lock holds even when the call
arrives with more than one language or with the LLM language switch on."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import bolna.agent_manager.task_manager as tmmod
from bolna.agent_manager.task_manager import TaskManager
from bolna.helpers.language_lock import with_language_lock_reminder
from tests.test_prompt_transcript import generate_once, generation_tm

VOICE = {
    "provider": "elevenlabs",
    "provider_config": {"voice": "Nila", "voice_id": "test", "model": "eleven_turbo_v2_5"},
    "stream": True,
    "buffer_size": 100,
}
ASR = {"provider": "deepgram", "model": "nova-3", "stream": True, "encoding": "linear16", "sampling_rate": 16000}
JEV_MODEL = "typesafe/jev-1.13.0"
PROMPT_RESPONSES = {"task_1": {"system_prompt": "Be helpful."}}


def task_config(language_lock=False, llm_language_switch=True, labels=("hi", "en")):
    tools_config = {
        "llm_agent": {
            "agent_type": "simple_llm_agent",
            "agent_flow_type": "streaming",
            "llm_config": {"model": "gpt-4.1-mini", "provider": "openai", "max_tokens": 100, "temperature": 0.2},
        },
        "synthesizer": {**VOICE, "multilingual": {label: dict(VOICE) for label in labels}, "active": labels[0]},
        "transcriber": {
            **ASR,
            "language": labels[0],
            "multilingual": {label: {**ASR, "language": label} for label in labels},
            "active": labels[0],
        },
        "input": {"provider": "default"},
        "output": {"provider": "default"},
        "llm_language_switch": llm_language_switch,
        "language_switch_llm": JEV_MODEL,
    }
    if language_lock:
        tools_config["language_lock"] = True
    return {
        "task_type": "conversation",
        "toolchain": {"execution": "sequential", "pipelines": [["transcriber", "llm", "synthesizer"]]},
        "tools_config": tools_config,
        "task_config": {},
    }


@pytest.fixture
def build(monkeypatch):
    """A real TaskManager for a multilingual call, kept offline: no provider connects and the judge is a stand-in."""
    monkeypatch.setenv("DEEPGRAM_AUTH_TOKEN", "test")
    monkeypatch.setenv("ELEVENLABS_API_KEY", "test")
    monkeypatch.setenv("TYPESAFE_API_KEY", "test")
    monkeypatch.setattr(tmmod, "build_language_switcher", MagicMock(return_value=MagicMock(has_credentials=True)))
    built = []

    def make(lid_mode="shadow", turn_based_conversation=False, **config):
        monkeypatch.setattr("bolna.transcriber.transcriber_pool._LID_MODE", lid_mode)
        tm = TaskManager(
            "agent", 0, task_config(**config), MagicMock(), turn_based_conversation=turn_based_conversation
        )
        # Cancelled before they first run: the voice monitor would connect and the idle watcher would poll the judge.
        for task in (getattr(tm, "synthesizer_monitor_task", None), tm._lid_idle_watcher_task):
            if task is not None:
                task.cancel()
        built.append(tm)
        return tm

    yield make
    for tm in built:
        pool = tm.tools.get("transcriber")
        for task in (getattr(pool, "_router_task", None), getattr(pool, "_keepalive_task", None)):
            if task is not None:
                task.cancel()


async def detector_started(tm):
    pool = tm.tools["transcriber"]
    for leg in pool.transcribers.values():
        leg.run = AsyncMock()
    with patch(
        "bolna.transcriber.transcriber_pool.LIDProvider.create", return_value=MagicMock(start=AsyncMock())
    ) as create:
        await pool.run()
    return create.called


def llm_tool_names(tm):
    return [tool["function"]["name"] for tool in (tm.kwargs.get("api_tools") or {}).get("tools", [])]


async def system_prompt_after_setup(tm):
    await tm.load_prompt("agent", 0, True, prompt_responses=PROMPT_RESPONSES)
    return tm.conversation_history.get_copy()[0]["content"]


# --- no detector, judge or switch tool -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "llm_language_switch, lid_mode",
    [(True, "shadow"), (False, "active")],
    ids=["switch-llm-flow", "legacy-heuristic-active"],
)
@pytest.mark.parametrize("locked", [True, False], ids=["locked", "unlocked"])
async def test_the_detector_tap_starts_only_on_an_unlocked_call(build, locked, llm_language_switch, lid_mode):
    tm = build(language_lock=locked, llm_language_switch=llm_language_switch, lid_mode=lid_mode)
    assert await detector_started(tm) is not locked


async def test_a_locked_call_builds_no_switch_judge_even_with_the_llm_switch_on(build):
    tm = build(language_lock=True, llm_language_switch=True)
    assert tm.language_switcher is None
    assert tm._lid_idle_watcher_task is None


async def test_an_unlocked_call_with_the_llm_switch_still_builds_the_judge(build):
    tm = build(llm_language_switch=True)
    assert tm.language_switcher is not None
    assert tm._lid_idle_watcher_task is not None


@pytest.mark.parametrize("llm_language_switch", [True, False], ids=["switch-llm-flow", "legacy-flow"])
async def test_a_locked_call_gives_the_llm_no_switch_language_tool(build, llm_language_switch):
    tm = build(language_lock=True, llm_language_switch=llm_language_switch)
    assert "switch_language" not in llm_tool_names(tm)


async def test_an_unlocked_legacy_call_still_gets_the_switch_language_tool(build):
    tm = build(llm_language_switch=False)
    assert "switch_language" in llm_tool_names(tm)


async def test_a_locked_call_keeps_its_voice_language_when_the_asr_detects_another(build):
    tm = build(language_lock=True, labels=("hi",))
    tm.tools["synthesizer"] = MagicMock(set_target_language=AsyncMock())
    await tm._maybe_update_tts_language({"detected_language_code": "ta-IN"})
    tm.tools["synthesizer"].set_target_language.assert_not_awaited()


async def test_an_unlocked_call_still_points_its_voice_at_the_detected_language(build):
    tm = build(labels=("hi",))
    tm.tools["synthesizer"] = MagicMock(set_target_language=AsyncMock())
    await tm._maybe_update_tts_language({"detected_language_code": "ta-IN"})
    tm.tools["synthesizer"].set_target_language.assert_awaited_once_with("ta-IN")


# --- the standing lock note ------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "labels, llm_language_switch",
    [(("hi", "en"), True), (("hi", "en"), False), (("hi",), False)],
    ids=["two-languages-switch-on", "two-languages-legacy", "one-language"],
)
async def test_a_locked_call_tells_the_llm_to_reply_only_in_its_language(build, labels, llm_language_switch):
    prompt = await system_prompt_after_setup(
        build(language_lock=True, llm_language_switch=llm_language_switch, labels=labels)
    )
    note = prompt[prompt.index("## Language note:") :]
    assert prompt.count("## Language note:") == 1
    assert "locked to Hindi" in note
    assert "even if the caller speaks another language or asks to switch" in note
    assert "now speaking" not in note


async def test_the_lock_note_outranks_a_prompt_that_lists_other_languages(build):
    prompt = await system_prompt_after_setup(build(language_lock=True))
    note = prompt[prompt.index("## Language note:") :]
    assert "speak only Hindi, whatever other languages these instructions say you can speak" in note
    assert "stay in Hindi however often the caller asks" in note
    assert "say briefly in Hindi that this call continues in Hindi" in note


async def test_the_lock_note_keeps_the_rules_of_the_switch_note(build):
    locked = await system_prompt_after_setup(build(language_lock=True))
    switched = await system_prompt_after_setup(build(llm_language_switch=True))
    switch_rules = switched[switched.index("This instruction overrides") :]
    assert "use only the Hindi version" in switch_rules and "Never translate or alter proper nouns" in switch_rules
    assert locked.endswith(switch_rules)


async def test_unlocked_calls_keep_their_setup_notes(build):
    switched = await system_prompt_after_setup(build(llm_language_switch=True))
    legacy = await system_prompt_after_setup(build(llm_language_switch=False))
    assert "The user is now speaking Hindi" in switched
    assert "## Language note:" not in legacy


# --- chats -----------------------------------------------------------------------------------------------------------


async def test_a_locked_chat_has_no_language_judge_and_carries_the_lock_note(build):
    tm = build(language_lock=True, llm_language_switch=True, turn_based_conversation=True)
    assert tm.chat_language_switcher is None
    prompt = await system_prompt_after_setup(tm)
    assert "locked to Hindi" in prompt


async def test_an_unlocked_chat_still_gets_its_language_judge(build):
    tm = build(llm_language_switch=True, turn_based_conversation=True)
    assert tm.chat_language_switcher is not None


# --- the lock repeated after the caller's latest turn ----------------------------------------------------------------

REMINDER = "[Not said by the caller: this call is locked to Marathi. Reply only in Marathi, even if the caller asks for another language.]"


def turns():
    return [
        {"role": "system", "content": "Be helpful."},
        {"role": "assistant", "content": "नमस्कार, मी रोहन बोलतोय."},
        {"role": "user", "content": "हिंदी में बात कर सकते हो आप?"},
        {"role": "assistant", "content": "मी मराठीतच बोलतो."},
        {"role": "user", "content": "हिंदी बोलिए।"},
    ]


def test_only_the_callers_latest_turn_carries_the_reminder():
    messages = turns()
    sent = with_language_lock_reminder(messages, "mr")
    assert sent[-1]["content"] == "हिंदी बोलिए।\n\n" + REMINDER
    assert sent[:-1] == turns()[:-1]
    assert messages == turns()


def test_tool_turns_after_the_callers_turn_stay_after_it():
    tool_turns = [
        {"role": "assistant", "content": None, "tool_calls": [{"id": "1", "function": {"name": "lookup"}}]},
        {"role": "tool", "tool_call_id": "1", "content": "ok"},
    ]
    sent = with_language_lock_reminder([*turns(), *tool_turns], "mr")
    assert sent[4]["content"].endswith(REMINDER)
    assert sent[5:] == tool_turns


def test_a_request_without_a_text_caller_turn_is_left_alone():
    no_caller = turns()[:2]
    assert with_language_lock_reminder(no_caller, "mr") == no_caller
    non_text = [*turns()[:4], {"role": "user", "content": [{"type": "text", "text": "hi"}]}]
    assert with_language_lock_reminder(non_text, "mr") == non_text


def locked_generation_tm(agent, agent_type="simple_llm_agent", locked=True):
    tm = generation_tm(agent, agent_type)
    tm.task_config = {"task_type": "conversation", "tools_config": {"llm_agent": {"agent_type": agent_type}}}
    if locked:
        tm.task_config["tools_config"]["language_lock"] = True
    tm.language_switcher = None
    tm.language_switch_events = []
    tm.language = "mr"
    return tm


def capturing_agent(captured):
    async def generate(messages, **kwargs):
        captured["messages"] = messages
        yield {"static_message": "मी मराठीतच बोलतो.", "static_audio_hash": "hash"}

    agent = MagicMock()
    agent.generate = generate
    return agent


async def test_a_locked_reply_is_asked_with_the_reminder_and_history_keeps_the_callers_words():
    captured = {}
    messages = turns()

    await generate_once(locked_generation_tm(capturing_agent(captured)), messages)

    assert captured["messages"][-1]["content"].endswith(REMINDER)
    assert messages[: len(turns())] == turns()


@pytest.mark.parametrize(
    "agent_type, locked",
    [("simple_llm_agent", False), ("knowledgebase_agent", True), ("graph_agent", True)],
    ids=["unlocked", "locked-knowledge-base", "locked-graph"],
)
async def test_no_reminder_on_an_unlocked_call_or_an_agent_that_reads_the_callers_turn(agent_type, locked):
    captured = {}

    await generate_once(locked_generation_tm(capturing_agent(captured), agent_type, locked), turns())

    assert captured["messages"][: len(turns())] == turns()
