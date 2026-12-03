"""Demo: post-call WhatsApp follow-up without telephony or provider keys.

Runs a whatsapp follow-up task through the real AssistantManager/TaskManager
chain against a local mock of Meta's Graph API, and prints the exact payload
the agent would send to WhatsApp. No Twilio/Deepgram/OpenAI keys needed.

    python examples/whatsapp_followup.py
"""

import asyncio
import os

from aiohttp import web

os.environ.setdefault("WHATSAPP_ACCESS_TOKEN", "demo-token")
os.environ.setdefault("WHATSAPP_PHONE_NUMBER_ID", "1234567890")

import bolna.agent_types.whatsapp_agent as whatsapp_module  # noqa: E402
from bolna.agent_manager.assistant_manager import AssistantManager  # noqa: E402
from bolna.models import Task, ToolsChainModel, ToolsConfig  # noqa: E402

received = []


async def handle_graph_api(request):
    body = await request.json()
    received.append(body)
    return web.json_response({"messages": [{"id": "wamid.demo-1"}]})


def build_agent_config():
    task = Task(
        task_type="whatsapp",
        tools_config=ToolsConfig(
            input={"format": "wav", "provider": "default"},
            output={"format": "wav", "provider": "default"},
            whatsapp={
                "message_type": "text",
                "message": "Thanks for calling, {name}! Quick recap: {summary}",
            },
        ),
        toolchain=ToolsChainModel(execution="sequential", pipelines=[["whatsapp"]]),
    ).dict()
    return {"agent_name": "whatsapp_followup_demo", "tasks": [task]}


async def main():
    app = web.Application()
    app.router.add_post("/{tail:.*}", handle_graph_api)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    whatsapp_module.GRAPH_API_BASE = f"http://127.0.0.1:{port}"

    manager = AssistantManager(
        build_agent_config(),
        ws=None,
        context_data={"recipient_data": {"to_number": "+919876543210"}},
    )
    async for task_id, output in manager.run(local=True):
        print(f"task {task_id} output: {output}")

    print("\nPayload the mock Meta endpoint received:")
    for body in received:
        print(body)

    # Chained after summarization/extraction tasks, the whatsapp task receives
    # their output as input_parameters and {placeholders} interpolate from it.
    print("\nChained after extraction + summarization, the same send interpolates:")
    from bolna.agent_types.whatsapp_agent import WhatsAppAgent

    agent = WhatsAppAgent(message_type="text", message="Thanks for calling, {name}! Quick recap: {summary}")
    result = await agent.execute(
        {
            "extraction_details": {"name": "Asha"},
            "summary": "Asked for a pricing demo on Tuesday.",
            "context_data": {"recipient_data": {"to_number": "+919876543210"}},
        }
    )
    print(f"status: {result}")
    print(f"message body: {received[-1]['text']['body']}")
    await runner.cleanup()


if __name__ == "__main__":
    asyncio.run(main())
