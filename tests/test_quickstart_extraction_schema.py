"""The local agent API stores generated schemas where extraction reads them."""

import json
from importlib import import_module
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from bolna.agent_manager import task_manager as task_manager_module
from bolna.agent_manager.task_manager import TaskManager


@pytest.mark.parametrize("method,path", [("POST", "/agent"), ("PUT", "/agent/existing-agent")])
@pytest.mark.parametrize("nested", [True, False], ids=["wrapped-config", "flat-config"])
async def test_quickstart_generation_persists_extraction_schema(monkeypatch, method, path, nested):
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6379")
    monkeypatch.setenv("EXTRACTION_PROMPT_GENERATION_MODEL", "test-schema-model")
    server = import_module("local_setup.quickstart_server")
    set_agent = AsyncMock()
    store_prompts = AsyncMock(return_value=True)
    monkeypatch.setattr(server.redis_client, "get", AsyncMock(return_value="{}"))
    monkeypatch.setattr(server.redis_client, "set", set_agent)
    monkeypatch.setattr(server, "store_file", store_prompts)
    schema = '{"rescheduled": "boolean"}'
    generate = AsyncMock(return_value=schema)
    monkeypatch.setattr(server, "LiteLLM", Mock(return_value=Mock(generate=generate)))

    description = "Extract whether the caller rescheduled their appointment."
    config = {"model": "gpt-4o-mini", "provider": "openai", "extraction_details": description}
    llm_agent = (
        {"agent_type": "simple_llm_agent", "agent_flow_type": "streaming", "llm_config": config} if nested else config
    )
    body = {
        "agent_config": {
            "agent_name": "Appointment Assistant",
            "tasks": [
                {
                    "task_type": "extraction",
                    "task_config": {},
                    "tools_config": {"llm_agent": llm_agent},
                    "toolchain": {"execution": "sequential", "pipelines": [["llm"]]},
                }
            ],
        },
        "agent_prompts": {},
    }
    transport = httpx.ASGITransport(app=server.app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.request(method, path, json=body)

    assert response.status_code == 200
    assert generate.await_args.kwargs["messages"][-1] == {"role": "user", "content": description}
    stored_task = json.loads(set_agent.await_args.args[1])["tasks"][0]
    stored_agent = stored_task["tools_config"]["llm_agent"]
    stored_config = stored_agent["llm_config"] if nested else stored_agent
    assert stored_config["extraction_json"] == schema

    monkeypatch.setattr(
        task_manager_module,
        "get_prompt_responses",
        AsyncMock(return_value=store_prompts.await_args.kwargs["file_data"]),
    )
    run_extraction = AsyncMock(return_value='{"rescheduled": true}')
    extraction_llm = Mock(generate=run_extraction, close=AsyncMock())
    monkeypatch.setitem(task_manager_module.SUPPORTED_LLM_PROVIDERS, "openai", Mock(return_value=extraction_llm))
    task_manager = TaskManager(
        "Appointment Assistant",
        1,
        stored_task,
        None,
        input_parameters={"messages": [{"role": "user", "content": "I changed my appointment to Friday."}]},
    )
    await task_manager.load_prompt("Appointment Assistant", 1, local=True)

    result = await task_manager.run()

    assert result["extracted_data"] == {"rescheduled": True}
    assert schema in run_extraction.await_args.args[0][0]["content"]
