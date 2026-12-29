import importlib
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

LOCAL_SETUP = Path(__file__).resolve().parent.parent / "local_setup"
API_KEY = "test-api-key"
AGENT_ID = "00000000-0000-0000-0000-000000000001"
HEADERS = {"authorization": f"Bearer {API_KEY}"}
CLEANUP_MODULES = ("local_auth", "quickstart_server")


@pytest.fixture
def quickstart(monkeypatch):
    """Import quickstart_server with test auth credentials and stubbed Redis/file storage."""
    monkeypatch.setenv("LOCAL_SETUP_API_KEY", API_KEY)
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6379")
    monkeypatch.syspath_prepend(str(LOCAL_SETUP))
    for name in CLEANUP_MODULES:
        sys.modules.pop(name, None)

    module = importlib.import_module("quickstart_server")
    redis_mock = MagicMock()
    redis_mock.get = AsyncMock(return_value=None)
    redis_mock.set = AsyncMock(return_value=True)
    redis_mock.exists = AsyncMock(return_value=0)
    redis_mock.delete = AsyncMock(return_value=1)
    monkeypatch.setattr(module, "redis_client", redis_mock)
    monkeypatch.setattr(module, "store_file", AsyncMock())

    yield module, redis_mock

    for name in CLEANUP_MODULES:
        sys.modules.pop(name, None)


def _client(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver")


def _agent_payload(task_type="conversation"):
    return {
        "agent_config": {
            "agent_name": "Quickstart Test Agent",
            "agent_type": "other",
            "tasks": [
                {
                    "task_type": task_type,
                    "task_config": {},
                    "toolchain": {"execution": "parallel", "pipelines": [["llm"]]},
                    "tools_config": {
                        "llm_agent": {
                            "agent_type": "simple_llm_agent",
                            "agent_flow_type": "streaming",
                            "llm_config": {
                                "provider": "openai",
                                "model": "gpt-4o-mini",
                                "extraction_details": "Collect caller name",
                            },
                        }
                    },
                }
            ],
        },
        "agent_prompts": {"task_1": {"system_prompt": "Be concise."}},
    }


async def test_get_missing_agent_returns_404(quickstart):
    module, redis_mock = quickstart
    redis_mock.get.return_value = None

    async with _client(module.app) as client:
        response = await client.get(f"/agent/{AGENT_ID}", headers=HEADERS)

    assert response.status_code == 404
    assert response.json() == {"detail": "Agent not found"}


async def test_get_existing_agent_returns_200(quickstart):
    module, redis_mock = quickstart
    stored = {"agent_name": "Existing Agent", "tasks": []}
    redis_mock.get.return_value = json.dumps(stored)

    async with _client(module.app) as client:
        response = await client.get(f"/agent/{AGENT_ID}", headers=HEADERS)

    assert response.status_code == 200
    assert response.json() == stored


async def test_edit_missing_agent_returns_404(quickstart):
    module, redis_mock = quickstart
    redis_mock.get.return_value = None

    async with _client(module.app) as client:
        response = await client.put(f"/agent/{AGENT_ID}", json=_agent_payload(), headers=HEADERS)

    assert response.status_code == 404
    assert response.json() == {"detail": "Agent not found"}


async def test_edit_agent_without_extraction_model_preserves_500_detail(quickstart, monkeypatch):
    module, redis_mock = quickstart
    redis_mock.get.return_value = json.dumps({"agent_name": "Existing Agent", "tasks": []})
    monkeypatch.delenv("EXTRACTION_PROMPT_GENERATION_MODEL", raising=False)

    async with _client(module.app) as client:
        response = await client.put(f"/agent/{AGENT_ID}", json=_agent_payload(task_type="extraction"), headers=HEADERS)

    assert response.status_code == 500
    assert response.json() == {"detail": "Extraction model not configured"}


async def test_edit_existing_agent_returns_200(quickstart):
    module, redis_mock = quickstart
    redis_mock.get.return_value = json.dumps({"agent_name": "Existing Agent", "tasks": []})

    async with _client(module.app) as client:
        response = await client.put(f"/agent/{AGENT_ID}", json=_agent_payload(), headers=HEADERS)

    assert response.status_code == 200
    assert response.json() == {"agent_id": AGENT_ID, "state": "updated"}
    redis_mock.set.assert_awaited_once()
    module.store_file.assert_awaited_once()


async def test_delete_missing_agent_returns_404(quickstart):
    module, redis_mock = quickstart
    redis_mock.exists.return_value = 0

    async with _client(module.app) as client:
        response = await client.delete(f"/agent/{AGENT_ID}", headers=HEADERS)

    assert response.status_code == 404
    assert response.json() == {"detail": "Agent not found"}
    redis_mock.delete.assert_not_awaited()


async def test_delete_existing_agent_returns_200(quickstart):
    module, redis_mock = quickstart
    redis_mock.exists.return_value = 1

    async with _client(module.app) as client:
        response = await client.delete(f"/agent/{AGENT_ID}", headers=HEADERS)

    assert response.status_code == 200
    assert response.json() == {"agent_id": AGENT_ID, "state": "deleted"}
    redis_mock.delete.assert_awaited_once_with(AGENT_ID)


@pytest.mark.parametrize("method", ["get", "put", "delete"])
async def test_crud_endpoints_return_500_when_redis_fails(quickstart, method):
    module, redis_mock = quickstart
    redis_mock.get.side_effect = RuntimeError("redis unavailable")
    redis_mock.exists.side_effect = RuntimeError("redis unavailable")

    async with _client(module.app) as client:
        if method == "put":
            response = await client.put(f"/agent/{AGENT_ID}", json=_agent_payload(), headers=HEADERS)
        else:
            response = await getattr(client, method)(f"/agent/{AGENT_ID}", headers=HEADERS)

    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error"}
