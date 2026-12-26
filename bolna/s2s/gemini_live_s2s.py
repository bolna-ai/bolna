import asyncio
import base64
import json
import time
from collections import deque
from typing import AsyncGenerator, List, Optional

import websockets

from bolna.constants import AUTO_LANGUAGE_VALUES
from bolna.helpers.logger_config import configure_logger
from bolna.helpers.utils import clean_gemini_schema
from .base_s2s import MAX_RECONNECT_ATTEMPTS, RECONNECT_DELAY_S, BaseS2SProvider
from .events import (
    AudioDelta,
    FunctionCall,
    FunctionCallCancelled,
    InputTranscript,
    Interrupted,
    ResponseDone,
    S2SError,
    S2SUsage,
    SessionExpiring,
    SessionReady,
    SessionResumed,
    SpeechStarted,
    SpeechStopped,
    TranscriptDelta,
)

logger = configure_logger(__name__)

GEMINI_LIVE_URL = (
    "wss://generativelanguage.googleapis.com/ws/"
    "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
)

# Caller audio kept while a tool call is pending: a few sentences, without unbounded growth on a slow tool.
HELD_AUDIO_MAX_S = 10
# After the last result, held input waits up to this long for the answer's first audio: replayed
# sooner, held speech cuts the answer off before the model has said the result.
ANSWER_HOLD_MAX_S = 2.0


class GeminiLiveS2S(BaseS2SProvider):
    """Gemini Live API speech-to-speech provider.

    Gemini caps an audio-only session at roughly 15 minutes, well inside a normal call, so
    the session is resumed transparently off the handle the server issues.
    """

    input_sample_rate = 16000
    output_sample_rate = 24000
    # A client turn interrupts generation, and the server cancels the paused tool call with it.
    # Caller speech does the same, so caller audio and keypad turns are held while a call is pending.
    can_prompt_during_tool_call = False

    def __init__(
        self,
        *,
        system_prompt: str,
        voice: str,
        model: str,
        api_key: str,
        tools: Optional[List[dict]] = None,
        language: Optional[str] = None,
        temperature: Optional[float] = None,
        start_sensitivity: Optional[str] = None,
        end_sensitivity: Optional[str] = None,
        vad_silence_duration_ms: Optional[int] = None,
        vad_prefix_padding_ms: Optional[int] = None,
        enable_session_resumption: bool = True,
        enable_context_compression: bool = True,
        **kwargs,
    ):
        super().__init__(
            system_prompt=system_prompt,
            voice=voice,
            model=model,
            api_key=api_key,
            tools=tools,
            **kwargs,
        )
        self.language = language
        self.temperature = temperature
        self.start_sensitivity = start_sensitivity
        self.end_sensitivity = end_sensitivity
        self.vad_silence_duration_ms = vad_silence_duration_ms
        self.vad_prefix_padding_ms = vad_prefix_padding_ms
        self.enable_session_resumption = enable_session_resumption
        self.enable_context_compression = enable_context_compression

        self._ws = None
        self._closed = False
        self._resumption_handle: Optional[str] = None
        self._reconnecting = False
        self._pending_tool_results: list = []
        self._turn_usage: Optional[S2SUsage] = None
        self._current_response_transcript = ""
        self._current_input_transcript = ""
        self._pending_tool_calls: set = set()
        self._held_audio: deque = deque()
        self._held_audio_bytes = 0
        self._held_dtmf: list = []
        self._answer_hold_until = 0.0
        # When the caller's latest words were spoken: the transcript's own end offset, else when they arrived.
        self.input_transcript_end_wall: Optional[float] = None
        # The model has started answering; caller words arriving now are late fragments of the answered utterance.
        self.model_answering = False
        # A complete turn has gone to Gemini (greeting, tool results, keypad), so a reply is coming before its first audio.
        self._reply_requested = False

    def _take_input_transcript(self) -> str:
        """Return the caller's accumulated words and reset, so they are emitted once."""
        text = self._current_input_transcript.strip()
        self._current_input_transcript = ""
        return text

    def take_unfinished_turn(self) -> tuple[str, Optional[S2SUsage]]:
        transcript, self._current_response_transcript = self._current_response_transcript.strip(), ""
        usage, self._turn_usage = self._turn_usage, None
        if self.has_open_turn():
            # The hangup cut the reply the way a barge-in does, so its latency row stays, marked cancelled.
            self.cancel_turn()
        else:
            self.clear_turn()
        return transcript, usage

    def has_open_turn(self) -> bool:
        # Only a reply already coming: the caller's own words would just prompt a new one nobody hears, yet billed.
        return self.model_answering or self._reply_requested

    def close_caller_utterance(self) -> list:
        """Events for a caller utterance the model has started answering, or that ended unanswered. Late fragments of
        an utterance already answered carry no speech stop: their end would pair a stale time with a later reply."""
        caller = self._take_input_transcript()
        if not caller:
            return []
        if self.model_answering:
            return [InputTranscript(caller, True)]
        return [SpeechStopped(user_stop_ts_wall=self.input_transcript_end_wall), InputTranscript(caller, True)]

    def offset_wall_time(self, offset) -> Optional[float]:
        """Wall-clock seconds of a transcript offset ('1.5s', from the start of the session's audio), None if absent."""
        return self.audio_ms_wall_time(_duration_to_ms(offset))

    async def connect(self) -> None:
        started = time.time()
        await self._open_session()
        self.connection_time = (time.time() - started) * 1000
        logger.info(f"Gemini Live connected in {self.connection_time:.0f}ms | model={self.model}")

    async def _open_session(self) -> None:
        url = f"{GEMINI_LIVE_URL}?key={self.api_key}"
        started = time.time()
        ws = await websockets.connect(url, max_size=None)
        self._ws = ws
        try:
            # Transcript offsets count from the start of this session's audio.
            self.reset_audio_frame_state()
            # A new session has no answer under way, and an interrupted one never sends its turnComplete.
            self.model_answering = False
            self._reply_requested = False
            logger.debug(f"Gemini Live socket open in {round((time.time() - started) * 1000)}ms")
            await self._send({"setup": self._build_setup()})

            # Gemini requires setupComplete before any other client message.
            raw = await asyncio.wait_for(ws.recv(), timeout=10)
            message = json.loads(raw)
            if "setupComplete" not in message:
                error = message.get("error", {})
                raise ConnectionError(f"Gemini Live setup failed: {error.get('message', json.dumps(message)[:200])}")
        except BaseException:
            if self._ws is ws:
                self._ws = None
            try:
                await ws.close()
            except Exception:
                pass
            raise
        if self._closed:
            if self._ws is ws:
                self._ws = None
            try:
                await ws.close()
            except Exception:
                pass
            return
        logger.debug(f"Gemini Live setup acknowledged in {round((time.time() - started) * 1000)}ms")

    def _build_setup(self) -> dict:
        generation_config: dict = {
            "responseModalities": ["AUDIO"],
            "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": self.voice}}},
        }
        # Gemini closes the session (1007) on a code that isn't BCP-47; leaving it out auto-detects.
        language = (self.language or "").strip()
        if language.lower() not in AUTO_LANGUAGE_VALUES:
            generation_config["speechConfig"]["languageCode"] = language
        if self.temperature is not None:
            generation_config["temperature"] = self.temperature

        setup: dict = {
            "model": self.model if self.model.startswith("models/") else f"models/{self.model}",
            "generationConfig": generation_config,
            "systemInstruction": {"parts": [{"text": self.system_prompt}]},
            "inputAudioTranscription": {},
            "outputAudioTranscription": {},
        }

        automatic_vad = {
            key: value
            for key, value in (
                ("startOfSpeechSensitivity", self.start_sensitivity),
                ("endOfSpeechSensitivity", self.end_sensitivity),
                ("silenceDurationMs", self.vad_silence_duration_ms),
                ("prefixPaddingMs", self.vad_prefix_padding_ms),
            )
            if value is not None
        }
        if automatic_vad:
            setup["realtimeInputConfig"] = {"automaticActivityDetection": automatic_vad}

        if self.tools:
            setup["tools"] = [{"functionDeclarations": self._format_tools()}]
        if self.enable_session_resumption:
            # An empty handle asks the server to start issuing them for this session.
            setup["sessionResumption"] = {"handle": self._resumption_handle} if self._resumption_handle else {}
        if self.enable_context_compression:
            setup["contextWindowCompression"] = {"slidingWindow": {}}
        return setup

    def _format_tools(self) -> list:
        declarations = []
        for tool in self.tools:
            spec = tool.get("function") if isinstance(tool, dict) and "function" in tool else tool
            if not isinstance(spec, dict) or "name" not in spec:
                logger.warning(f"S2S: dropping malformed tool entry: {tool!r}")
                continue
            declaration = {"name": spec["name"], "description": spec.get("description", "")}
            parameters = spec.get("parameters")
            if parameters:
                # An unsupported schema key does not just drop the tool: Gemini rejects the
                # whole setup frame, so the call ends before the model ever connects.
                declaration["parameters"] = clean_gemini_schema(parameters)
            declarations.append(declaration)
        return declarations

    async def send_audio(self, pcm_bytes: bytes) -> None:
        if self._reconnecting or not self._ws:
            return  # Brief gap while the session is restored; dropping is better than raising.
        if self._holding_input():
            # Silence in its place keeps the stream continuous without the VAD hearing the caller.
            self._hold_audio(pcm_bytes)
            await self._send_audio_frame(b"\x00" * len(pcm_bytes))
            return
        await self._release_held_input()
        await self._send_audio_frame(pcm_bytes)

    async def _send_audio_frame(self, pcm_bytes: bytes, spoken_at: Optional[float] = None) -> None:
        await self._send(
            {
                "realtimeInput": {
                    "audio": {
                        "data": base64.b64encode(pcm_bytes).decode("ascii"),
                        "mimeType": f"audio/pcm;rate={self.input_sample_rate}",
                    }
                }
            }
        )
        # Transcript offsets count every frame Gemini received, held-input silence and replayed audio included.
        if self._ws:
            self.record_audio_frame(pcm_bytes, spoken_at)

    def _holding_input(self) -> bool:
        """A tool call is pending, or the answer to its result has no audio yet."""
        return bool(self._pending_tool_calls) or time.time() < self._answer_hold_until

    def _hold_audio(self, pcm_bytes: bytes) -> None:
        """Keep the most recent HELD_AUDIO_MAX_S of caller audio, each frame with the time it arrived."""
        self._held_audio.append((pcm_bytes, time.time()))
        self._held_audio_bytes += len(pcm_bytes)
        max_bytes = HELD_AUDIO_MAX_S * self.input_sample_rate * 2
        while self._held_audio_bytes > max_bytes:
            self._held_audio_bytes -= len(self._held_audio.popleft()[0])

    async def _release_held_input(self) -> None:
        """Replay held caller audio as one burst, then held keypad digits, in the order they arrived."""
        while self._held_audio and not self._holding_input():
            chunk, arrived_at = self._held_audio.popleft()
            self._held_audio_bytes -= len(chunk)
            await self._send_audio_frame(chunk, spoken_at=arrived_at)
        while self._held_dtmf and not self._holding_input():
            await self._send_dtmf_turn(self._held_dtmf.pop(0))

    def tool_call_finished(self, call_id: str) -> None:
        self._pending_tool_calls.discard(call_id)

    async def receive_events(self) -> AsyncGenerator:
        yield SessionReady(connection_time_ms=self.connection_time or 0.0)
        attempts = 0
        while not self._closed:
            try:
                async for event in self._receive_events_impl():
                    attempts = 0  # the session is producing traffic again
                    yield event
                if self._closed:
                    return
            except websockets.ConnectionClosed as e:
                if self._closed:
                    return
                logger.warning(f"Gemini Live connection closed: code={e.code} reason={e.reason!r}")

            if not self._can_resume():
                yield S2SError(message="Gemini Live session ended and cannot be resumed", code="session_ended")
                return

            attempts += 1
            if attempts > MAX_RECONNECT_ATTEMPTS:
                yield S2SError(
                    message=f"Gemini Live closed {attempts} times without recovering",
                    code="reconnect_exhausted",
                )
                return
            if attempts > 1:
                await asyncio.sleep(RECONNECT_DELAY_S)
            try:
                started = time.time()
                await self._resume_session()
                yield SessionResumed(reconnect_ms=(time.time() - started) * 1000)
            except Exception as e:
                yield S2SError(message=f"Gemini Live resume failed: {e}", code="resume_failed")
                return

    def _can_resume(self) -> bool:
        return self.enable_session_resumption and bool(self._resumption_handle) and not self._closed

    async def _resume_session(self) -> None:
        if self._closed:
            return
        self._reconnecting = True
        try:
            if self._ws:
                try:
                    await self._ws.close()
                except Exception:
                    pass
                self._ws = None
            await self._open_session()
            if self._closed:
                return
            logger.info("Gemini Live session resumed")
            # Pending calls are not carried into a resumed session, so the caller is heard again.
            self._pending_tool_calls.clear()
            self._answer_hold_until = 0.0
        finally:
            self._reconnecting = False

    async def _receive_events_impl(self) -> AsyncGenerator:
        async for raw in self._ws:
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")
            message = json.loads(raw)

            if "sessionResumptionUpdate" in message:
                update = message["sessionResumptionUpdate"]
                if update.get("resumable") and update.get("newHandle"):
                    self._resumption_handle = update["newHandle"]
                continue

            if "goAway" in message:
                time_left = message["goAway"].get("timeLeft")
                yield SessionExpiring(time_left_ms=_duration_to_ms(time_left))
                continue

            if "toolCall" in message:
                for call in message["toolCall"].get("functionCalls", []):
                    self._pending_tool_calls.add(call.get("id", ""))
                    yield FunctionCall(
                        name=call.get("name", ""),
                        call_id=call.get("id", ""),
                        arguments=json.dumps(call.get("args", {})),
                    )
                continue

            if "toolCallCancellation" in message:
                call_ids = message["toolCallCancellation"].get("ids", [])
                self._pending_tool_calls.difference_update(call_ids)
                yield FunctionCallCancelled(call_ids=call_ids)
                continue

            if "usageMetadata" in message:
                # Gemini reports usage in its own message, not on turnComplete, so hold it
                # until the turn closes or the tokens never reach billing.
                usage = _map_usage(message["usageMetadata"])
                self._turn_usage = (self._turn_usage or S2SUsage()) + usage
                self._accumulate_usage(usage)

            server_content = message.get("serverContent")
            if not server_content:
                continue

            if server_content.get("interrupted"):
                partial = self._current_response_transcript.strip()
                self._current_response_transcript = ""
                self.cancel_turn()
                if partial:
                    # turnComplete never arrives for an interrupted turn, so without this
                    # what the caller heard before barging in goes unrecorded.
                    yield TranscriptDelta(content=partial, is_final=True)
                self.model_answering = False
                self._reply_requested = False
                yield Interrupted()
                continue

            transcription = server_content.get("inputTranscription")
            if transcription and transcription.get("text"):
                # Gemini has no response.created, so the caller's transcript is the earliest
                # signal that a turn is under way and is what first-audio latency measures from.
                self._start_turn_clock()
                if not self._current_input_transcript and not self.model_answering:
                    yield SpeechStarted(user_start_ts_wall=self.offset_wall_time(transcription.get("startOffset")))
                # Gemini streams the caller's words in fragments with no finality flag.
                # Marking each one final would record a single sentence as several turns.
                self._current_input_transcript += transcription["text"]
                self.input_transcript_end_wall = self.offset_wall_time(transcription.get("endOffset")) or time.time()
                yield InputTranscript(content=transcription["text"], is_final=False)

            # The caller's utterance is complete once the model starts answering it.
            if (server_content.get("outputTranscription") or {}).get("text") or (
                server_content.get("modelTurn") or {}
            ).get("parts"):
                for event in self.close_caller_utterance():
                    yield event
                self.model_answering = True

            transcription = server_content.get("outputTranscription")
            if transcription and transcription.get("text"):
                text = transcription["text"]
                self._current_response_transcript += text
                yield TranscriptDelta(content=text, is_final=False)

            for part in (server_content.get("modelTurn") or {}).get("parts", []):
                inline_data = part.get("inlineData")
                if not inline_data or not inline_data.get("data"):
                    continue
                self.record_first_audio()
                self._answer_hold_until = 0.0
                yield AudioDelta(data=base64.b64decode(inline_data["data"]))

            if server_content.get("turnComplete"):
                # Backstop for a turn that completed without the model ever answering.
                for event in self.close_caller_utterance():
                    yield event
                self.model_answering = False
                self._reply_requested = False
                transcript = self._current_response_transcript.strip()
                if transcript:
                    yield TranscriptDelta(content=transcript, is_final=True)
                turn_usage, self._turn_usage = self._turn_usage, None
                self.end_turn(turn_usage)
                self._current_response_transcript = ""
                yield ResponseDone(transcript=transcript, usage=turn_usage)

    async def send_function_result(self, call_id: str, name: str, result: str) -> None:
        # Gemini wants a JSON object per response, and batches them in one toolResponse.
        try:
            payload = json.loads(result)
            if not isinstance(payload, dict):
                payload = {"result": payload}
        except (ValueError, TypeError):
            payload = {"result": result}
        self._pending_tool_results.append({"id": call_id, "name": name, "response": payload})

    def _start_turn_clock(self) -> None:
        """Gemini can be prompted from several places; only the first one opens the turn."""
        if self._turn_start_time is None:
            self.start_turn()

    async def commit_function_results(self) -> None:
        if not self._pending_tool_results:
            return
        self._start_turn_clock()
        responses, self._pending_tool_results = self._pending_tool_results, []
        # Gemini resumes generating on its own once the results land, so there is no
        # separate trigger the way OpenAI needs response.create.
        await self._send({"toolResponse": {"functionResponses": responses}})
        self._reply_requested = True
        # Only once the results are on the wire can held caller audio no longer cancel them.
        self._pending_tool_calls.difference_update(response["id"] for response in responses)
        if not self._pending_tool_calls:
            self._answer_hold_until = time.time() + ANSWER_HOLD_MAX_S

    async def trigger_response(self, instructions: Optional[str] = None) -> None:
        self._start_turn_clock()
        text = instructions or "Greet the user as instructed."
        await self._send(
            {"clientContent": {"turns": [{"role": "user", "parts": [{"text": text}]}], "turnComplete": True}}
        )
        self._reply_requested = True

    async def send_dtmf(self, digits: str) -> None:
        if self._holding_input() or self._held_audio or self._held_dtmf:
            # A keypad turn cancels a pending call; held ones go out after the held audio.
            self._held_dtmf.append(digits)
            return
        await self._send_dtmf_turn(digits)

    async def _send_dtmf_turn(self, digits: str) -> None:
        await self._send(
            {
                "clientContent": {
                    "turns": [{"role": "user", "parts": [{"text": f"[The user pressed the keypad digits: {digits}]"}]}],
                    "turnComplete": True,
                }
            }
        )
        self._reply_requested = True

    async def disconnect(self) -> None:
        self._closed = True
        self._pending_tool_calls.clear()
        self._held_audio.clear()
        self._held_audio_bytes = 0
        self._held_dtmf.clear()
        self._answer_hold_until = 0.0
        if self._ws:
            try:
                await self._ws.close()
            except Exception as e:
                logger.warning(f"Error closing Gemini Live WS: {e}")
            self._ws = None

    async def _send(self, payload: dict) -> None:
        if not self._ws:
            return
        try:
            await self._ws.send(json.dumps(payload))
        except Exception as e:
            logger.error(f"Error sending to Gemini Live: {e}")
            raise


def _duration_to_ms(duration) -> Optional[int]:
    """Convert a protobuf duration string such as '9.5s' to milliseconds."""
    if duration is None:
        return None
    if isinstance(duration, (int, float)):
        return int(duration * 1000)
    try:
        return int(float(str(duration).rstrip("s")) * 1000)
    except ValueError:
        return None


def _map_usage(usage: dict) -> S2SUsage:
    """Flatten Gemini usageMetadata, keeping the audio/text split that billing prices apart."""
    by_modality = {}
    for prefix, field in (("input", "promptTokensDetails"), ("output", "responseTokensDetails")):
        for entry in usage.get(field) or []:
            modality = (entry.get("modality") or "").lower()
            if modality in ("audio", "text"):
                by_modality[f"{prefix}_{modality}_tokens"] = entry.get("tokenCount", 0) or 0
    return S2SUsage(
        input_tokens=usage.get("promptTokenCount", 0) or 0,
        output_tokens=usage.get("responseTokenCount", 0) or 0,
        cached_tokens=usage.get("cachedContentTokenCount", 0) or 0,
        **by_modality,
    )
