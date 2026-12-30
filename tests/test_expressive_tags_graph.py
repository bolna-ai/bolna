"""Graph agents with expressive tags on: every node's reply prompt carries the voice's tag guide; routing sees neither
the guide nor the tags."""

from unittest.mock import AsyncMock, MagicMock, patch

from bolna.agent_manager.task_manager import TaskManager
from bolna.agent_types.graph_agent import GraphAgent
from bolna.synthesizer.elevenlabs_synthesizer import ElevenlabsV3Synthesizer

ASK = {
    "id": "ask",
    "node_type": "llm",
    "prompt": "Ask when they want to travel.",
    "edges": [{"to_node_id": "bye", "condition": "the caller gave a date"}],
}
BYE = {"id": "bye", "node_type": "llm", "prompt": "Say goodbye.", "edges": []}
STAY = {"function_name": "stay_on_current_node", "arguments": {}}


def _agent(guide=""):
    cfg = {"agent_information": "You are Riya.", "model": "gpt-4o-mini", "current_node_id": "ask", "nodes": [ASK, BYE]}
    with (
        patch("bolna.agent_types.graph_agent.SUPPORTED_LLM_PROVIDERS", {"openai": MagicMock(return_value=MagicMock())}),
        patch("bolna.agent_types.graph_agent.OpenAiLLM", return_value=MagicMock()),
    ):
        agent = GraphAgent(cfg)
    agent.expression_guide = guide
    return agent


def _task_manager(expressive_tags, monkeypatch):
    monkeypatch.setenv("RAG_SERVER_URL", "http://rag")
    tm = TaskManager.__new__(TaskManager)
    tm.task_config = {
        "task_type": "conversation",
        "tools_config": {
            "transcriber": {"language": "en"},
            "synthesizer": {},
            "llm_agent": {"agent_type": "graph_agent", "llm_config": {"nodes": [], "current_node_id": "start"}},
        },
    }
    tm.kwargs, tm.context_data, tm.llm_config = {}, None, {}
    tm._language, tm.turn_based_conversation, tm.run_id = "en", False, "run"
    tm.expressive_tags = expressive_tags
    tm.tools = {
        "synthesizer": ElevenlabsV3Synthesizer(
            voice="v",
            voice_id="v",
            model="eleven_v4_turbo",
            synthesizer_key="k",
            task_manager_instance=MagicMock(),
            expressive_tags=expressive_tags,
        )
    }
    return tm


def test_a_graph_agent_is_given_the_guide_of_its_voice(monkeypatch):
    for on in (True, False):
        tm = _task_manager(on, monkeypatch)
        with patch("bolna.agent_manager.task_manager.GraphAgent") as graph_agent:
            tm._TaskManager__get_agent_object(None, "graph_agent")
        guide = graph_agent.return_value.expression_guide
        assert ("<<warm>>" in guide and "[[pause" in guide) if on else guide == "", on


async def test_every_node_reply_prompt_carries_the_guide():
    messages = await _agent("GUIDE: use [[pause 400]]")._build_messages([{"role": "user", "content": "Hi"}])
    assert "GUIDE: use [[pause 400]]" in messages[0]["content"]
    plain = await _agent()._build_messages([{"role": "user", "content": "Hi"}])
    assert "GUIDE" not in plain[0]["content"]


async def test_routing_sees_neither_the_guide_nor_the_tags():
    agent = _agent("GUIDE: use [[pause 400]]")
    agent.routing_llm.route = AsyncMock(return_value=STAY)
    history = [
        {"role": "assistant", "content": "<<warm>> Sure! [[pause 400]] When do you want to travel?"},
        {"role": "user", "content": "Next Monday"},
    ]
    node = agent.get_node_by_id("ask")
    await agent._decide_next_node_llm(node, node["edges"], history, 0.0)
    sent = agent.routing_llm.route.call_args.args[0]
    assert "GUIDE" not in sent[0]["content"]
    assert {"role": "assistant", "content": "Sure! When do you want to travel?"} in sent
