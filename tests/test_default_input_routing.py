"""DefaultInputHandler routes text and audio through their own pipeline indices and rejects unconfigured
modalities without sending transcriber EOS or stopping the listener."""

import asyncio
import base64

from bolna.input_handlers.default import DefaultInputHandler


def _make_handler(input_types, turn_based_conversation=False, queue=None):
    queues = {"transcriber": asyncio.Queue(), "llm": asyncio.Queue()}
    return DefaultInputHandler(
        queues=queues,
        input_types=input_types,
        queue=queue,
        turn_based_conversation=turn_based_conversation,
    )


async def test_text_only_input_routes_to_text_sequence():
    handler = _make_handler(input_types={"text": 0})

    result = await handler.process_message({"type": "text", "data": "hello"})

    assert result is None
    packet = handler.queues["llm"].get_nowait()
    assert packet["data"] == "hello"
    assert packet["meta_info"]["type"] == "text"
    assert packet["meta_info"]["sequence"] == 0
    assert handler.queues["transcriber"].empty()


async def test_mixed_modalities_use_distinct_sequences():
    handler = _make_handler(input_types={"audio": 0, "text": 1})
    encoded = base64.b64encode(b"\x00\x01").decode()

    await handler.process_message({"type": "audio", "data": encoded})
    await handler.process_message({"type": "text", "data": "typed"})

    audio_packet = handler.queues["transcriber"].get_nowait()
    text_packet = handler.queues["llm"].get_nowait()
    assert audio_packet["meta_info"]["sequence"] == 0
    assert text_packet["meta_info"]["sequence"] == 1


async def test_text_sent_to_audio_only_agent_returns_error_without_queuing():
    handler = _make_handler(input_types={"audio": 0})

    result = await handler.process_message({"type": "text", "data": "hello"})

    assert result == {"message": "Text input is not configured for this task"}
    assert handler.queues["llm"].empty()
    assert handler.queues["transcriber"].empty()


async def test_audio_sent_to_text_only_agent_returns_error_without_queuing():
    handler = _make_handler(input_types={"text": 0})
    encoded = base64.b64encode(b"\x00\x01").decode()

    result = await handler.process_message({"type": "audio", "data": encoded})

    assert result == {"message": "Audio input is not configured for this task"}
    assert handler.queues["transcriber"].empty()
    assert handler.queues["llm"].empty()


async def test_turn_based_chat_falls_back_when_only_audio_pipeline_declared():
    handler = _make_handler(input_types={"audio": 0}, turn_based_conversation=True)

    result = await handler.process_message({"type": "text", "data": "hi"})

    assert result is None
    packet = handler.queues["llm"].get_nowait()
    assert packet["meta_info"]["sequence"] == 0
    assert packet["meta_info"]["bypass_synth"] is True


async def test_unconfigured_modality_does_not_emit_eos_or_stop_listener():
    queue = asyncio.Queue()
    handler = _make_handler(input_types={"text": 0}, queue=queue)
    encoded = base64.b64encode(b"\x00\x01").decode()
    queue.put_nowait({"type": "audio", "data": encoded})
    queue.put_nowait({"type": "text", "data": "still alive"})

    task = asyncio.create_task(handler._listen())
    packet = await asyncio.wait_for(handler.queues["llm"].get(), timeout=2)
    handler.running = False
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass

    assert packet["data"] == "still alive"
    assert packet["meta_info"]["sequence"] == 0
    assert handler.queues["transcriber"].empty()
    assert handler.input_stream_ended is False


async def test_none_input_types_returns_controlled_error():
    handler = _make_handler(input_types=None)
    encoded = base64.b64encode(b"\x00\x01").decode()

    text_result = await handler.process_message({"type": "text", "data": "hello"})
    audio_result = await handler.process_message({"type": "audio", "data": encoded})

    assert text_result == {"message": "Text input is not configured for this task"}
    assert audio_result == {"message": "Audio input is not configured for this task"}
    assert handler.queues["llm"].empty()
    assert handler.queues["transcriber"].empty()
