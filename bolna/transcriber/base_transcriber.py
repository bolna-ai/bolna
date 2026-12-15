import audioop  # removed in Python 3.13: frame_dbfs needs another RMS before that upgrade
import bisect
import json
import math
import time
import uuid
from collections import deque
from typing import Callable
from dotenv import load_dotenv
from bolna.constants import (
    CALLER_DIGITAL_SILENCE_DBFS,
    CALLER_NOISE_FLOOR_PERCENTILE,
    CALLER_NOISE_FLOOR_WINDOW_S,
    CALLER_SILENCE_SUPPRESSED_SHARE,
    CALLER_VOICED_MARGIN_DB,
    CALLER_VOICED_MIN_DBFS,
    CALLER_VOICED_RUNS_KEPT,
    FORCE_FINALIZE_HARD_CAP_S,
    FORCE_FINALIZE_SILENCE_GAP_S,
    PCM16_SCALE,
)
from bolna.enums import SpeechTimeSource
from websockets.frames import OK_CLOSE_CODES
from bolna.helpers.logger_config import configure_logger
from bolna.helpers.utils import timestamp_ms

load_dotenv()
logger = configure_logger(__name__)


def frame_dbfs(data, mulaw: bool) -> float:
    """A frame's RMS level in dBFS; digital silence reads as the 16-bit floor, about -90 dBFS."""
    pcm = audioop.ulaw2lin(data, 2) if mulaw else data
    return 20 * math.log10(max(audioop.rms(pcm, 2), 1) / PCM16_SCALE)


class BaseTranscriber:
    # A multilingual pool with lazy legs closes and reopens a leg mid-call (toggle_connection, then run());
    # a provider whose connect or close blocks the event loop sets this False to keep its legs connected.
    reopens_mid_call = True

    def __init__(self, input_queue=None):
        self.input_queue = input_queue
        self.connection_on = True
        self.callee_speaking = False
        self.caller_speaking = False  # the latest caller frame sent is voiced, see observe_caller_frame
        self.meta_info = None
        self.transcription_start_time = 0
        self.last_vocal_frame_time = None  # wall time of the last voiced caller frame sent
        self.previous_request_id = None
        self.current_request_id = None
        self.connection_time = None
        self.turn_latencies = []
        self.connection_error = None
        self.is_transcript_sent_for_processing = False
        self.agent_context_source = None
        self.reset_audio_frame_state()
        self.closed_connections_billed_s = 0.0
        self.audio_sent_s = 0.0
        self.provider_audio_duration_s = None
        # Caller speech the provider heard start but returned no words for: start/end epoch ms and provider.
        self.speech_without_transcript_events = []
        self.open_speech_burst = None
        # A burst a timeout closed: words the caller was already speaking can still retract it, until the next speech
        # start or the provider's utterance end settles it.
        self.timed_out_speech_burst = None
        # Caller frame levels (dBFS) over the noise-floor window: (wall time, level) oldest first, and sorted.
        self.caller_frame_levels = deque()
        self.caller_sorted_levels = []
        # Recent stretches of voiced caller frames as [start, end] wall seconds, oldest first; the last is still
        # going while caller_speaking.
        self.caller_voiced_runs = deque(maxlen=CALLER_VOICED_RUNS_KEPT)
        # When the previous final arrived (wall seconds); voice before it is that turn's, or the agent's echo.
        self.previous_final_wall = None

    def speech_burst_started(self, provider: str) -> None:
        """The provider heard speech start. It stays recorded as unheard unless words arrive before it closes."""
        self.close_speech_burst()
        self.timed_out_speech_burst = None
        self.open_speech_burst = {"start_epoch_ms": timestamp_ms(), "end_epoch_ms": None, "provider": provider}
        self.speech_without_transcript_events.append(self.open_speech_burst)

    def speech_burst_heard(self, first_word_wall: float | None = None) -> bool:
        """Words arrived, so the open burst was heard, as was one a timeout closed after these words began (wall
        seconds): the caller was talking through it. False when a timed-out burst ended before them, or when they
        can't be placed; it stays recorded as unheard."""
        timed_out, self.timed_out_speech_burst = self.timed_out_speech_burst, None
        if self.open_speech_burst is not None:
            self.speech_without_transcript_events.remove(self.open_speech_burst)
            self.open_speech_burst = None
        elif timed_out is not None:
            if first_word_wall is None or first_word_wall * 1000 > timed_out["end_epoch_ms"]:
                return False
            self.speech_without_transcript_events.remove(timed_out)
        return True

    def speech_burst_timed_out(self) -> None:
        """Stop waiting for the open burst's words on a timeout, without settling it: words for speech the caller
        was making through it can still arrive."""
        burst = self.open_speech_burst
        if self.close_speech_burst():
            self.timed_out_speech_burst = burst

    def settle_speech_burst(self) -> bool:
        """The provider's utterance end: stop waiting for words, for the open burst or one a timeout closed. True
        when such a burst got none."""
        timed_out, self.timed_out_speech_burst = self.timed_out_speech_burst, None
        return self.close_speech_burst() or timed_out is not None

    def speech_burst_ended(self) -> None:
        """The provider's end of speech. Words can still trail it, so the burst stays open until it closes."""
        if self.open_speech_burst is not None and self.open_speech_burst["end_epoch_ms"] is None:
            self.open_speech_burst["end_epoch_ms"] = timestamp_ms()

    def close_speech_burst(self) -> bool:
        """Stop waiting for words; True when the burst it closes got none."""
        if self.open_speech_burst is None:
            return False
        self.speech_burst_ended()
        self.open_speech_burst = None
        return True

    def reset_billed_audio(self) -> None:
        """Start a connection's billing window. A pool reconnect reuses the instance, so the window
        that ends here moves into the call total rather than carrying into the next connection."""
        self.closed_connections_billed_s += self._connection_billed_s()
        self.audio_sent_s = 0.0
        self.provider_audio_duration_s = None

    def count_audio_sent(self, num_bytes: int, sample_rate: int, mulaw: bool = False) -> None:
        self.audio_sent_s += num_bytes / ((1 if mulaw else 2) * sample_rate)

    def _connection_billed_s(self) -> float:
        """The provider's own billed duration when it reports one, else the audio actually sent."""
        if self.provider_audio_duration_s is not None:
            return self.provider_audio_duration_s
        return self.audio_sent_s

    def billed_audio_s(self) -> float:
        """The call's ASR usage: every closed connection plus the one still open. task_manager reads
        this at teardown because after a hangup it stops reading closing packets after the first."""
        return self.closed_connections_billed_s + self._connection_billed_s()

    def record_server_close(self, error, provider: str) -> None:
        """Keep a close the provider started with an error code as the connection error, unless one is set."""
        frame = getattr(error, "rcvd", None)
        if frame is None or frame.code in OK_CLOSE_CODES or error.rcvd_then_sent is False or self.connection_error:
            return
        self.connection_error = f"{provider} closed the connection ({frame.code}): {frame.reason}"

    def closing_meta(self) -> dict:
        """Meta for the connection's transcriber_connection_closed packet. Closes the billing window, so
        a second packet for the same connection reports 0 and the call total counts it once."""
        meta = dict(getattr(self, "meta_info", None) or {})
        meta["transcriber_duration"] = round(self._connection_billed_s(), 4)
        self.reset_billed_audio()
        if self.connection_error:
            meta["connection_error"] = self.connection_error
        return meta

    def set_agent_context_source(self, source: Callable[[], str | None]) -> None:
        """Point at the agent's latest spoken reply, for providers that bias the caller's next turn with it."""
        self.agent_context_source = source

    def reset_audio_frame_state(self) -> None:
        """Restart the audio position -> send-time map; ASR stream positions restart per connection."""
        self.audio_cursor_s = 0.0
        self.audio_frame_timestamps = []
        self.num_frames = 0
        self.connection_start_time = None

    def record_audio_frame(self, frame_seconds: float, send_timestamp: float) -> None:
        """Book a sent frame against the stream cursor, mapping its audio position to the send time."""
        if frame_seconds <= 0.0:
            # 0.0 marks a path that does not hand audio over at real-time pace; no position holds.
            return
        frame_start = self.audio_cursor_s
        self.audio_cursor_s += frame_seconds
        self.audio_frame_timestamps.append((frame_start, self.audio_cursor_s, send_timestamp))
        self.num_frames += 1

    def audio_position_wall_time(self, audio_position_s):
        """Wall-clock seconds the caller spoke this stream position, or None if no frame holds it.

        Each frame is sent as it fills, so its last sample is heard at its send time. Mapping through
        the frame keeps standby gaps and keepalive bursts out of it, unlike one stream-start anchor."""
        if audio_position_s is None or not self.audio_frame_timestamps:
            return None
        # Frames tile the stream in order, so the first one ending at or after the position holds it.
        index = bisect.bisect_left(self.audio_frame_timestamps, audio_position_s, key=lambda frame: frame[1])
        if index == len(self.audio_frame_timestamps):
            last_start, last_end, last_send = self.audio_frame_timestamps[-1]
            return last_send / 1000 + (audio_position_s - last_end)
        frame_start, frame_end, send_timestamp = self.audio_frame_timestamps[index]
        if audio_position_s < frame_start:
            return None
        return send_timestamp / 1000 - (frame_end - audio_position_s)

    def observe_caller_frame(self, ws_data_packet: dict, mulaw: bool, now: float) -> None:
        """Judge a caller frame sent at `now` (wall seconds) voiced or not: its energy at least a margin above the
        line's noise floor and above an absolute floor. A voiced frame's send time, its last sample, becomes
        last_vocal_frame_time. Audio is linear16, or mulaw as the sender books it; pool keepalives are not the caller.
        Digital silence is never voiced and stays out of the floor, which measures the line's noise; on a line mostly
        in digital silence (silence suppression) there is no noise to measure and only the absolute floor applies."""
        data = ws_data_packet.get("data")
        if ws_data_packet.get("keepalive") or not isinstance(data, (bytes, bytearray)) or not data:
            return
        if not mulaw and len(data) % 2:
            return  # audioop rejects a partial sample
        level = frame_dbfs(data, mulaw)
        # A frame's audio began where the previous frame's ended.
        frame_began_at = self.caller_frame_levels[-1][0] if self.caller_frame_levels else now
        was_speaking = self.caller_speaking
        self.caller_frame_levels.append((now, level))
        if level >= CALLER_DIGITAL_SILENCE_DBFS:
            bisect.insort(self.caller_sorted_levels, level)
        while self.caller_frame_levels[0][0] < now - CALLER_NOISE_FLOOR_WINDOW_S:
            dropped_level = self.caller_frame_levels.popleft()[1]
            if dropped_level >= CALLER_DIGITAL_SILENCE_DBFS:
                del self.caller_sorted_levels[bisect.bisect_left(self.caller_sorted_levels, dropped_level)]
        silent_share = 1 - len(self.caller_sorted_levels) / len(self.caller_frame_levels)
        if level < CALLER_DIGITAL_SILENCE_DBFS:
            self.caller_speaking = False
        elif silent_share > CALLER_SILENCE_SUPPRESSED_SHARE:
            self.caller_speaking = level >= CALLER_VOICED_MIN_DBFS
        else:
            floor_index = int(CALLER_NOISE_FLOOR_PERCENTILE * (len(self.caller_sorted_levels) - 1))
            noise_floor = self.caller_sorted_levels[floor_index]
            self.caller_speaking = level >= max(noise_floor + CALLER_VOICED_MARGIN_DB, CALLER_VOICED_MIN_DBFS)
        if self.caller_speaking:
            self.last_vocal_frame_time = now
            if was_speaking:
                self.caller_voiced_runs[-1][1] = now
            else:
                self.caller_voiced_runs.append([frame_began_at, now])

    def should_force_finalize(self, idle_s: float, interim_timeout: float, now: float) -> bool:
        """A turn with no new interim for idle_s is stuck past interim_timeout. A stalled provider can't tell the
        caller is still talking, so force it once they have been quiet for the silence gap; past the hard cap force
        it anyway, so steady noise read as voice can't hold the turn open."""
        if idle_s <= interim_timeout:
            return False
        if idle_s > interim_timeout + FORCE_FINALIZE_HARD_CAP_S:
            return True
        return self.last_vocal_frame_time is None or now - self.last_vocal_frame_time >= FORCE_FINALIZE_SILENCE_GAP_S

    def caller_utterance_by_energy(
        self, lower_bound_wall: float | None, bound_wall: float | None = None
    ) -> tuple[float, float] | None:
        """The caller's last utterance by frame energy, as (start, end) wall seconds.

        It ends with the last voiced run begun by bound_wall, the latest the turn can have ended: a run begun after it
        is a later sound or the next utterance. It starts at the first run before that one with no pause of
        FORCE_FINALIZE_SILENCE_GAP_S or longer between them, not before lower_bound_wall, since voice before that is
        another turn's. None while the caller is still voiced in the closing run, or when it ended before the bound."""
        if lower_bound_wall is None:
            return None
        # Google's final runs on its gRPC thread while the sender keeps adding runs: list() copies the deque in one
        # C call under the GIL, where a Python loop over it can see it change and raise.
        runs = [tuple(run) for run in list(self.caller_voiced_runs)]
        for index in range(len(runs) - 1, -1, -1):
            run_start, run_end = runs[index]
            if bound_wall is not None and run_start > bound_wall:
                continue
            if (self.caller_speaking and index == len(runs) - 1) or run_end < lower_bound_wall:
                return None
            utterance_start = run_start
            while index > 0:
                previous_start, previous_end = runs[index - 1]
                if previous_end < lower_bound_wall or utterance_start - previous_end >= FORCE_FINALIZE_SILENCE_GAP_S:
                    break
                index -= 1
                utterance_start = previous_start
            return max(utterance_start, lower_bound_wall), run_end
        return None

    def stamp_caller_speech_end(
        self,
        turn_start_epoch_ms: float | None,
        provider_end_wall: float | None = None,
        estimated_end_wall: float | None = None,
    ) -> dict:
        """At a final, place the caller's speech end by frame energy, one method for every ASR vendor, and set it as
        the stop time the interruption manager reads. Returns the turn row's fields: that end, the provider's own end
        beside it for comparison, the start used, and whether each came from energy, the provider or an estimate.

        The onset a vendor publishes in meta_info is the turn's start. Without one, energy gives the start too, bounded
        by the previous final (on the first, by turn_start_epoch_ms), and passes it to the latency snapshot alone. The
        estimate is the vendor's own guess, by default now less the user_stop_offset_ms it set, as the interruption
        manager takes it. Without a voiced run in the turn: the provider's end, else the estimate, kept between the
        turn's start and now."""
        now = time.time()
        row_start_wall = None if turn_start_epoch_ms is None else turn_start_epoch_ms / 1000
        onset = self.meta_info.get("user_start_ts_wall")
        turn_start_wall = onset if onset is not None else row_start_wall
        earliest = turn_start_wall if turn_start_wall is not None else -math.inf
        # A start stamped when the first transcript arrived can follow the caller's end, so it bounds only a first turn.
        lower_bound_wall = onset if onset is not None else self.previous_final_wall
        if lower_bound_wall is None:
            lower_bound_wall = row_start_wall
        if provider_end_wall is not None and provider_end_wall > now:
            provider_end_wall = None  # past the final's arrival: a frame-mapping slip (e.g. after a reconnect)
        if estimated_end_wall is None:
            estimated_end_wall = now - (self.meta_info.get("user_stop_offset_ms") or 0) / 1000
        bound_wall = provider_end_wall if provider_end_wall is not None else estimated_end_wall

        utterance = self.caller_utterance_by_energy(lower_bound_wall, bound_wall)
        if utterance is not None and utterance[1] <= now:
            speech_start, speech_end = utterance
            start_source = end_source = SpeechTimeSource.ENERGY
        else:
            speech_start, start_source = turn_start_wall, SpeechTimeSource.ESTIMATED
            if provider_end_wall is not None and provider_end_wall >= earliest:
                speech_end, end_source = provider_end_wall, SpeechTimeSource.PROVIDER
            else:
                speech_end, end_source = min(max(estimated_end_wall, earliest), now), SpeechTimeSource.ESTIMATED
        if onset is not None:
            speech_start, start_source = onset, SpeechTimeSource.PROVIDER

        self.meta_info["user_stop_ts_wall"] = speech_end
        # Only the latency snapshot reads this; user_start_ts_wall also times barge-in, so it stays the provider's.
        if start_source == SpeechTimeSource.ENERGY:
            self.meta_info["user_energy_start_ts_wall"] = speech_start
        else:
            self.meta_info.pop("user_energy_start_ts_wall", None)
        self.previous_final_wall = now
        return {
            "user_speech_start_epoch_ms": None if speech_start is None else speech_start * 1000,
            "speech_start_source": start_source.value,
            "user_speech_end_epoch_ms": speech_end * 1000,
            "provider_speech_end_epoch_ms": None if provider_end_wall is None else provider_end_wall * 1000,
            "speech_end_source": end_source.value,
        }

    def meta_for_speech_stamp(self, stamp: dict) -> dict:
        """meta_info for a final whose utterance `stamp` placed. Once a newer utterance has been committed, the shared
        meta_info holds that one's stop and start, which the final's reply timing would otherwise read."""
        meta = dict(self.meta_info)
        meta["user_stop_ts_wall"] = stamp["user_speech_end_epoch_ms"] / 1000
        start_ms = stamp["user_speech_start_epoch_ms"]
        meta.pop("user_energy_start_ts_wall", None)
        if stamp["speech_start_source"] == SpeechTimeSource.PROVIDER.value and start_ms is not None:
            meta["user_start_ts_wall"] = start_ms / 1000
        else:
            meta.pop("user_start_ts_wall", None)
            if stamp["speech_start_source"] == SpeechTimeSource.ENERGY.value and start_ms is not None:
                meta["user_energy_start_ts_wall"] = start_ms / 1000
        return meta

    def _upsert_turn_latency(self, entry: dict) -> None:
        """Replace existing turn_latencies entry with matching turn_id, or append if new."""
        # task_manager overwrites meta_info["turn_id"] with its own counter, so publish the ASR id separately.
        if entry.get("turn_id") is not None and isinstance(self.meta_info, dict):
            self.meta_info["asr_turn_id"] = entry["turn_id"]
        for i, t in enumerate(self.turn_latencies):
            if t.get("turn_id") == entry.get("turn_id"):
                self.turn_latencies[i] = entry
                return
        self.turn_latencies.append(entry)

    def update_meta_info(self):
        self.meta_info["request_id"] = self.current_request_id if self.current_request_id else None
        self.meta_info["previous_request_id"] = self.previous_request_id
        self.meta_info["origin"] = "transcriber"

    @staticmethod
    def generate_request_id():
        return str(uuid.uuid4())

    async def signal_transcription_begin(self, msg):
        send_begin_packet = False
        self.meta_info["request_id"] = self.current_request_id

        if not self.callee_speaking:
            self.callee_speaking = True
            logger.debug("Making callee speaking true")
            self.transcription_start_time = time.time() - msg["duration"]
            send_begin_packet = True

        return send_begin_packet

    async def log_latency_info(self):
        transcription_completion_time = time.time()
        if self.last_vocal_frame_time:
            logger.info(
                f"################ Time latency: For request {self.meta_info['request_id']}, user started speaking at {self.transcription_start_time}, last audio frame received at {self.last_vocal_frame_time} transcription_completed_at {transcription_completion_time} overall latency {transcription_completion_time - self.last_vocal_frame_time}"
            )
        else:
            logger.info(
                f"No confidence for the last vocal timeframe. Over transcription time {transcription_completion_time - self.transcription_start_time}"
            )

    async def _close(self, ws, data):
        if ws is None:
            # TEMP LOG
            logger.warning("Transcriber websocket already closed, skipping close message")
            return
        try:
            await ws.send(json.dumps(data))
        except Exception as e:
            logger.error(f"Error while closing transcriber stream {e}")

    async def cleanup(self):
        """Clean up transcriber resources. Override in subclasses."""
        pass

    async def discard_open_turn(self):
        """Close the turn in progress without delivering it, as a multilingual call switches away.

        Override where the provider can leave a turn open; the default has nothing to close.
        """
        pass

    def is_connected(self):
        """True while the provider connection is usable.

        The websocket transcribers own their socket for the lifetime of transcribe(), so the task
        is the connection. Azure is SDK-driven, owns no such task, and overrides this.
        """
        task = getattr(self, "transcription_task", None)
        return task is not None and not task.done()

    def calculate_interim_to_final_latencies(self, interim_details):
        """Calculate time from first/last interim to final result."""
        if not interim_details:
            return None, None
        now = time.time()
        first_received_at = interim_details[0].get("received_at")
        last_received_at = interim_details[-1].get("received_at")
        first_interim_to_final_ms = round((now - first_received_at) * 1000, 2) if first_received_at else None
        last_interim_to_final_ms = round((now - last_received_at) * 1000, 2) if last_received_at else None
        return first_interim_to_final_ms, last_interim_to_final_ms
