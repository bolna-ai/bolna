"""OpenAI Realtime: a socket that drops mid-response must not leave that response's state behind."""

import asyncio

from bolna.s2s.events import ResponseDone, SessionResumed
from tests.test_s2s_providers import FakeWS, drain, make_openai


def _dropping_ws(frames):
    ws = FakeWS(frames)
    ws.close_after_drain = True
    return ws


class TestReconnectMidResponse:
    async def test_reconnect_releases_the_turn_gate(self):
        # The dropped session never sends response.done for the response it had open.
        provider = make_openai()
        provider._ws = _dropping_ws([{"type": "response.created", "response": {"id": "resp_1"}}])

        async def fake_connect():
            provider._ws = _dropping_ws([])
            provider._closed = True  # ends the resume loop after this session drains

        provider.connect = fake_connect
        events = await drain(provider)
        assert any(isinstance(e, SessionResumed) for e in events)
        assert provider._response_done_event.is_set()
        assert provider.open_response_id is None

        # A tool result after the reconnect is committed at once, not after the 5s gate timeout.
        provider._ws = FakeWS()
        await asyncio.wait_for(provider.commit_function_results(), timeout=1)
        assert provider._ws.sent_of_type("response.create")

    async def test_dropped_response_text_does_not_leak_into_the_next_response(self):
        provider = make_openai()
        provider._ws = _dropping_ws(
            [
                {"type": "response.created", "response": {"id": "resp_1"}},
                {"type": "response.output_audio_transcript.done", "transcript": "Your order ships"},
            ]
        )

        async def fake_connect():
            provider._ws = _dropping_ws(
                [
                    {"type": "response.created", "response": {"id": "resp_2"}},
                    {"type": "response.output_audio_transcript.done", "transcript": "Sorry, where were we?"},
                    {"type": "response.done", "response": {"id": "resp_2", "status": "completed"}},
                ]
            )
            provider._closed = True

        provider.connect = fake_connect
        done = [e for e in await drain(provider) if isinstance(e, ResponseDone)]
        assert [e.transcript for e in done] == ["Sorry, where were we?"]
