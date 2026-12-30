import bisect
import time
from abc import ABC, abstractmethod
from collections import deque
from typing import AsyncGenerator, Callable, List, Optional

from bolna.constants import S2S_AUDIO_FRAMES_KEPT_S
from bolna.helpers.function_calling_helpers import strip_server_owned_ids

from .events import S2SUsage

# Without a cap, a provider that closes every connection is re-dialled for the whole call.
# The first retry skips the delay, so a single transient drop costs the caller nothing.
MAX_RECONNECT_ATTEMPTS = 5
RECONNECT_DELAY_S = 0.5


class BaseS2SProvider(ABC):
    """Provider-agnostic interface for speech-to-speech models.

    Each provider declares its own audio rates; callers resample against those attributes
    rather than hardcoding, since the two providers differ on input rate.
    """

    input_sample_rate: int
    output_sample_rate: int = 24000
    # Whether trigger_response can run while a tool call awaits its result without cancelling it.
    can_prompt_during_tool_call: bool = True

    def __init__(
        self,
        *,
        system_prompt: str,
        voice: str,
        model: str,
        api_key: str,
        tools: Optional[List[dict]] = None,
        **kwargs,
    ):
        self.system_prompt = system_prompt
        self.voice = voice
        self.model = model
        self.api_key = api_key
        self.tools = strip_server_owned_ids(tools or [])
        self.connection_time: Optional[float] = None
        self.turn_latencies: list = []
        self.first_audio_latencies: list = []
        self.usage_total = S2SUsage()
        self._turn_start_time: Optional[float] = None
        self._turn_first_audio_ms: Optional[float] = None
        # The call's sequence id for the open response; the task manager owns it. Standalone, responses count up.
        self.sequence_id_source: Callable[[], int] = lambda: len(self.turn_latencies)
        self.reset_audio_frame_state()

    def set_sequence_id_source(self, source: Callable[[], int]) -> None:
        """Number latency rows with the call's own sequence ids, which its end-to-end rows carry too."""
        self.sequence_id_source = source

    def _accumulate_usage(self, usage: S2SUsage) -> S2SUsage:
        self.usage_total = self.usage_total + usage
        return usage

    def reset_audio_frame_state(self) -> None:
        """Restart the audio position -> send-time map; a provider's audio positions restart per session."""
        self.audio_cursor_s = 0.0
        self.audio_frame_timestamps: deque = deque()

    def record_audio_frame(self, pcm_bytes: bytes, spoken_at: Optional[float] = None) -> None:
        """Book PCM-16 audio just sent against the stream cursor, keyed to when the caller spoke it: its send time,
        or spoken_at for audio held back and sent later. Only the last S2S_AUDIO_FRAMES_KEPT_S of audio stay mapped;
        a position before them reads as unknown."""
        frame_seconds = len(pcm_bytes) / (2 * self.input_sample_rate)
        if frame_seconds <= 0.0:
            return
        frame_start = self.audio_cursor_s
        self.audio_cursor_s += frame_seconds
        self.audio_frame_timestamps.append(
            (frame_start, self.audio_cursor_s, time.time() if spoken_at is None else spoken_at)
        )
        while self.audio_frame_timestamps[0][1] < self.audio_cursor_s - S2S_AUDIO_FRAMES_KEPT_S:
            self.audio_frame_timestamps.popleft()

    def audio_position_wall_time(self, audio_position_s: Optional[float]) -> Optional[float]:
        """Wall-clock seconds the caller spoke this position of the audio sent this session, None if unknown.

        A frame's last sample was spoken when the frame arrived: its send time, or the time recorded for audio sent
        later. Mapping through the frames keeps audio held back (welcome gate, reconnects) out of the result."""
        if audio_position_s is None or not self.audio_frame_timestamps:
            return None
        index = bisect.bisect_left(self.audio_frame_timestamps, audio_position_s, key=lambda frame: frame[1])
        if index == len(self.audio_frame_timestamps):
            last_start, last_end, last_sent = self.audio_frame_timestamps[-1]
            return last_sent + (audio_position_s - last_end)
        frame_start, frame_end, sent_at = self.audio_frame_timestamps[index]
        if audio_position_s < frame_start:
            return None
        return sent_at - (frame_end - audio_position_s)

    def audio_ms_wall_time(self, audio_position_ms) -> Optional[float]:
        """audio_position_wall_time for a position in milliseconds."""
        return None if audio_position_ms is None else self.audio_position_wall_time(audio_position_ms / 1000)

    def start_turn(self) -> None:
        """Open the latency clock for one model response."""
        self._turn_start_time = time.time()
        self._turn_first_audio_ms = None

    def clear_turn(self) -> None:
        self._turn_start_time = None
        self._turn_first_audio_ms = None

    def cancel_turn(self) -> None:
        """The caller barged in: record the open response as cancelled, then close it."""
        if self._turn_start_time is not None:
            self.turn_latencies.append({**self.turn_row(), "cancelled_at_epoch_ms": round(time.time() * 1000, 2)})
        self.clear_turn()

    def record_first_audio(self) -> None:
        if self._turn_start_time is None or self._turn_first_audio_ms is not None:
            return
        self._turn_first_audio_ms = round((time.time() - self._turn_start_time) * 1000, 2)
        self.first_audio_latencies.append(self._turn_first_audio_ms)

    def turn_row(self) -> dict:
        """The open response as an LLM-shaped latency entry, which is the shape observability reads.
        Epoch stamps are put on the call clock at teardown."""
        sequence_id = self.sequence_id_source()
        return {
            "sequence_id": sequence_id,
            "turn_id": sequence_id,
            # No ASR leg: a response answers the caller turn it is numbered by, which joins it to its end-to-end row.
            "asr_turn_id": sequence_id,
            "model": self.model,
            "llm_start_epoch_ms": round(self._turn_start_time * 1000, 2),
            "first_token_latency_ms": self._turn_first_audio_ms,
        }

    def end_turn(self, usage: Optional[S2SUsage] = None) -> None:
        """Close the turn as a latency entry."""
        if self._turn_start_time is None:
            return
        entry = self.turn_row()
        entry["total_stream_duration_ms"] = round((time.time() - self._turn_start_time) * 1000, 2)
        if usage is not None:
            entry["input_tokens"] = usage.input_tokens
            entry["output_tokens"] = usage.output_tokens
            entry["cached_tokens"] = usage.cached_tokens
        self.turn_latencies.append(entry)
        self.clear_turn()

    def take_unfinished_turn(self) -> tuple[str, Optional[S2SUsage]]:
        """The open turn's agent text and usage, for a call that ends before the provider closes the turn."""
        return "", None

    def has_open_turn(self) -> bool:
        """Whether a turn is under way whose usage arrives only when the provider closes it."""
        return False

    def close_caller_utterance(self) -> list:
        """Events finalising caller words the provider is still holding open."""
        return []

    @abstractmethod
    async def connect(self) -> None:
        """Open the session and block until the provider accepts the config."""

    @abstractmethod
    async def send_audio(self, pcm_bytes: bytes) -> None:
        """Send PCM-16 mono audio at input_sample_rate."""

    @abstractmethod
    async def receive_events(self) -> AsyncGenerator:
        """Yield provider-agnostic events until the session ends."""

    @abstractmethod
    async def send_function_result(self, call_id: str, name: str, result: str) -> None:
        """Queue one tool result for the model."""

    @abstractmethod
    async def commit_function_results(self) -> None:
        """Flush queued tool results and let the model continue."""

    @abstractmethod
    async def trigger_response(self, instructions: Optional[str] = None) -> None:
        """Ask the model to speak without new user audio, used for the welcome message."""

    @abstractmethod
    async def disconnect(self) -> None:
        """Close the session."""

    async def send_dtmf(self, digits: str) -> None:
        """Forward telephony keypad digits to the model."""
        raise NotImplementedError(f"{type(self).__name__} does not support DTMF")

    def tool_call_finished(self, call_id: str) -> None:
        """The tool task for call_id has ended, whether or not its result reached the model."""
