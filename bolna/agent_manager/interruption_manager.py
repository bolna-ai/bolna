import re
import time
from typing import Dict, List, Optional, Set, Tuple
from bolna.constants import GOODBYE_SIGN_OFF_WORDS
from bolna.helpers.logger_config import configure_logger

logger = configure_logger(__name__)


class InterruptionManager:
    """Manages interruption state and turn-taking for voice conversations."""

    def __init__(
        self,
        number_of_words_for_interruption: int = 3,
        accidental_interruption_phrases: list = None,
        incremental_delay: int = 900,
        minimum_wait_duration: int = 0,
    ):
        # User speaking state
        self.callee_speaking: bool = False
        self.callee_speaking_start_time: float = -1

        # Sequence management (-1 reserved for background audio)
        self.curr_sequence_id: int = 0
        self.sequence_ids: Set[int] = {-1}

        # Turn tracking
        self.turn_id: int = 0

        # Timing state
        self.let_remaining_audio_pass_through: bool = False
        self.time_since_first_interim_result: float = -1
        self.required_delay_before_speaking: float = 0
        self.incremental_delay: int = incremental_delay
        self.utterance_end_time: float = -1
        self.last_interim_ts: float = -1
        self.last_interim_text: str = ""

        # Configuration
        self.number_of_words_for_interruption: int = number_of_words_for_interruption
        self.accidental_interruption_phrases: Set[str] = set(accidental_interruption_phrases or [])
        self.minimum_wait_duration: int = minimum_wait_duration

        # Live interruption counters
        self.user_interrupted_agent_count: int = 0
        self.agent_interrupted_user_count: int = 0
        self.barge_in_recovery_count: int = 0
        self._awaiting_recovery: bool = False

        # Per-event records; timestamps converted to call-relative ms in get_interruption_stats()
        self.interruption_events: List[Dict] = []
        self._open_event: Optional[Dict] = None  # latest event awaiting user_end_s

        # ASR turn IDs active at interruption time; used to annotate was_interrupted on turn_latencies
        self.interrupted_transcriber_turn_ids: Set = set()

        # Speaking time accumulators (talk-to-listen ratio)
        self._total_user_speaking_ms: float = 0.0
        self._total_agent_speaking_ms: float = 0.0
        self._agent_speaking_start_time: float = -1  # -1 when agent not speaking
        self.agent_speaking_end_ts: float = -1  # estimated playback end of the open window; -1 when unknown
        self._last_sent_sequence_id: Optional[int] = None  # one user_bot_latencies row per reply
        self.longest_agent_monologue_ms: float = 0.0

        self._adjusted_user_stop_ts: Optional[float] = None
        self._last_user_start_ts: float = -1
        self._pending_user_start_ts: float = -1  # snapshot of user_start paired with _adjusted_user_stop_ts
        # The utterance's start a transcriber placed by audio energy, for the snapshot's row only; -1 when none.
        self.pending_utterance_start_ts: float = -1
        self.user_bot_latencies: List[Dict] = []
        # Arrival of the first below-threshold interim over agent audio, and when the caller last stopped speaking.
        self.first_ignored_interim_ts: float = -1
        self.last_speech_ended_ts: float = -1

        logger.info(
            f"InterruptionManager initialized: "
            f"words_for_interruption={number_of_words_for_interruption}, "
            f"incremental_delay={incremental_delay}ms"
        )

    # ── Audio gate ────────────────────────────────────────────────────────────

    def get_audio_send_status(self, sequence_id: int, history_length: int = 0) -> str:
        """
        Centralized decision for whether audio should be sent.

        Returns:
        - "SEND" - audio should be sent now
        - "BLOCK" - audio should be discarded (invalid/cancelled sequence)
        - "WAIT" - audio should be delayed (grace period active)
        """
        # Check 1: Invalid sequence - discard
        if sequence_id not in self.sequence_ids:
            return "BLOCK"

        # Check 2: User is speaking - hold audio until they stop
        # Only invalid sequences (from real interruptions) get hard BLOCK above
        if self.callee_speaking:
            logger.info(f"Audio status=WAIT - user is speaking")
            return "WAIT"

        # Check 3: Grace period (only after first 2 turns to avoid latency on welcome)
        if history_length > 2:
            time_since_utterance_end = self.get_time_since_utterance_end()
            if time_since_utterance_end != -1 and time_since_utterance_end < self.incremental_delay:
                logger.info(
                    f"Audio status=WAIT - grace period: {time_since_utterance_end:.0f}ms / {self.incremental_delay}ms"
                )
                return "WAIT"

        return "SEND"

    # ── Interruption gate ─────────────────────────────────────────────────────

    def should_trigger_interruption(
        self,
        word_count: int,
        transcript: str,
        is_audio_playing: bool,
        welcome_played: bool,
        over_goodbye: bool = False,
    ) -> bool:
        """Returns True if user speech should trigger an interruption."""
        if not is_audio_playing or not welcome_played:
            return False

        if self.number_of_words_for_interruption == 0:
            return False

        return word_count > self.number_of_words_for_interruption or self._is_stop_phrase(transcript, over_goodbye)

    def is_false_interruption(
        self,
        word_count: int,
        transcript: str,
        is_audio_playing: bool,
        welcome_played: bool,
        over_goodbye: bool = False,
    ) -> bool:
        """Returns True if final transcript should be ignored (too short, not a phrase match)."""
        if not is_audio_playing or not welcome_played:
            return False

        return word_count <= self.number_of_words_for_interruption and not self._is_stop_phrase(
            transcript, over_goodbye
        )

    def _is_stop_phrase(self, transcript: str, over_goodbye: bool) -> bool:
        """A phrase that cuts the agent off on its own; said over a goodbye, a sign-off answers it instead."""
        if transcript.strip() not in self.accidental_interruption_phrases:
            return False
        return not (over_goodbye and self.is_sign_off(transcript))

    @staticmethod
    def is_sign_off(transcript: str) -> bool:
        """The reply ends with a sign-off word, whatever its casing and punctuation ("bye", " bye", "Okay, bye.")."""
        words = re.findall(r"[a-z']+", transcript.lower())
        return bool(words) and words[-1] in GOODBYE_SIGN_OFF_WORDS

    # ── Speech lifecycle callbacks ────────────────────────────────────────────

    def on_user_speech_started(self, user_start_ts_wall: Optional[float] = None) -> None:
        """Called when user starts speaking (first interim transcript received).

        user_start_ts_wall is the provider's speech onset. The first interim lands an ASR delay after
        it, so stamping arrival put a short utterance's start after its provider-measured end."""
        if not self.callee_speaking:
            self.callee_speaking = True
            self.callee_speaking_start_time = time.time()
            self.stamp_user_start(user_start_ts_wall, self.callee_speaking_start_time)
            logger.info("User started speaking")

    def stamp_user_start(self, user_start_ts_wall: Optional[float], fallback_ts: float) -> None:
        """Record the start of the caller's current utterance: the provider's onset, else fallback_ts
        (when its first interim arrived) unless this utterance already has a start."""
        # Providers replace the onset at each turn start, so a repeat is a later segment of the same turn.
        if user_start_ts_wall is not None and user_start_ts_wall <= time.time():
            self._last_user_start_ts = user_start_ts_wall
        # A start stamped since the caller last stopped is kept: it came from this utterance's ignored interim.
        elif self._last_user_start_ts <= self.last_speech_ended_ts:
            self._last_user_start_ts = fallback_ts

    def on_interim_transcript_received(self) -> None:
        """Called on each interim transcript to update timing state."""
        self.let_remaining_audio_pass_through = False

        if self.time_since_first_interim_result == -1:
            self.time_since_first_interim_result = time.time() * 1000
            logger.info(f"First interim at {self.time_since_first_interim_result}")

    def on_user_speech_ended(
        self,
        update_utterance_time: bool = True,
        stop_offset_ms: int = 0,
        user_stop_ts_wall: Optional[float] = None,
        utterance_start_ts_wall: Optional[float] = None,
    ) -> None:
        """Called when user stops speaking (speech_final / UtteranceEnd).

        update_utterance_time=False keeps the grace period anchored to the last
        real turn (use for false interruptions or late UtteranceEnd events).

        user_stop_ts_wall (if present) is preferred over now - stop_offset_ms
        for user_bot_latencies; the former avoids vendor endpointing lag.

        utterance_start_ts_wall is the utterance's start from audio energy, where the transcriber has no
        provider onset; it becomes the row's start and nothing else.
        """
        self.callee_speaking = False
        self.last_speech_ended_ts = time.time()
        self.let_remaining_audio_pass_through = True
        self.time_since_first_interim_result = -1
        self.last_interim_ts = -1
        self.last_interim_text = ""

        now_s = time.time()
        if update_utterance_time:
            self.utterance_end_time = now_s * 1000
            if user_stop_ts_wall is not None:
                self._adjusted_user_stop_ts = user_stop_ts_wall
            else:
                self._adjusted_user_stop_ts = now_s - (stop_offset_ms / 1000.0)
            # A start after this utterance's end is not its start (speech begun since, or stamped on arrival).
            start_is_own = self._last_user_start_ts <= self._adjusted_user_stop_ts
            self._pending_user_start_ts = self._last_user_start_ts if start_is_own else -1
            starts_before_end = (
                utterance_start_ts_wall is not None and utterance_start_ts_wall <= self._adjusted_user_stop_ts
            )
            self.pending_utterance_start_ts = utterance_start_ts_wall if starts_before_end else -1

        if self.callee_speaking_start_time > 0:
            self._total_user_speaking_ms += (now_s - self.callee_speaking_start_time) * 1000
            self.callee_speaking_start_time = -1  # prevent double-count on duplicate speech-ended signals

        if self._open_event is not None and self._open_event.get("user_end_s") is None:
            # Same clock as the event's onset-based start.
            self._open_event["user_end_s"] = user_stop_ts_wall if user_stop_ts_wall is not None else now_s
            self._open_event = None

        logger.info("User speech ended")

    # ── Interruption event callbacks ──────────────────────────────────────────

    def on_interruption_triggered(self, asr_turn_id: Optional[int] = None) -> None:
        """User barged in while agent was speaking. user_end_s filled later by on_user_speech_ended()."""
        self.turn_id += 1
        self.user_interrupted_agent_count += 1
        self._awaiting_recovery = True
        self._finalize_agent_speaking_session()
        self.invalidate_pending_responses()

        event: Dict = {
            "type": "user_interrupted_agent",
            "turn_id": self.turn_id,
            "asr_turn_id": asr_turn_id,
            "user_start_s": self._last_user_start_ts if self.callee_speaking_start_time > 0 else None,
            "user_end_s": None,
            "recovery_completed": False,
        }
        self.interruption_events.append(event)
        self._open_event = event

        logger.info(
            f"Interruption triggered — turn_id={self.turn_id}, user_interrupted_agent_count={self.user_interrupted_agent_count}"
        )

    def on_agent_interrupted_user(self, asr_turn_id: Optional[int] = None) -> None:
        """Agent responded prematurely and was cancelled within the grace period.
        Does NOT set _awaiting_recovery — recovery is only tracked for user barge-ins
        to keep barge_in_recovery_rate denominator consistent with user_interrupted_agent_count.
        user_end_s left open; filled by on_user_speech_ended() when user finishes speaking.
        """
        self.agent_interrupted_user_count += 1

        event: Dict = {
            "type": "agent_interrupted_user",
            "turn_id": self.turn_id,
            "asr_turn_id": asr_turn_id,
            "user_start_s": self._last_user_start_ts if self.callee_speaking_start_time > 0 else None,
            "user_end_s": None,
            "recovery_completed": False,
        }
        self.interruption_events.append(event)
        self._open_event = event

        logger.info(f"Agent interrupted user — agent_interrupted_user_count={self.agent_interrupted_user_count}")

    def record_interrupted_transcriber_turn(self, turn_id) -> None:
        """Store ASR turn_id at interruption time for was_interrupted annotation at call end."""
        if turn_id is not None:
            self.interrupted_transcriber_turn_ids.add(turn_id)
            logger.info(f"Recorded interrupted transcriber turn_id={turn_id}")

    # ── Agent speaking lifecycle ──────────────────────────────────────────────

    def on_agent_speech_started(self, sequence_id: int, playing_until: Optional[float] = None) -> None:
        """Agent audio entering the SEND path. playing_until is the estimated playback end of the audio
        queued so far, which ends the speaking window; without it the window runs to on_agent_speech_ended.
        Replies (sequence_id != -1) get one user_bot_latencies row each, on their first audio."""
        now_s = time.time()
        if 0 < self.agent_speaking_end_ts < now_s:
            # The previous stretch had finished playing before this audio went out.
            self._finalize_agent_speaking_session()
        if self._agent_speaking_start_time <= 0:
            self._agent_speaking_start_time = now_s
        if playing_until is not None:
            self.agent_speaking_end_ts = max(playing_until, self._agent_speaking_start_time)

        # Fixed lines (welcome, idle prompt, hangup, handoff) answer no caller utterance.
        if sequence_id == -1 or sequence_id == self._last_sent_sequence_id:
            return
        self._last_sent_sequence_id = sequence_id

        if self._adjusted_user_stop_ts is not None:
            latency_ms = (now_s - self._adjusted_user_stop_ts) * 1000
            # Start and end both come from the snapshot taken when the utterance ended.
            user_start_ts = self._pending_user_start_ts
            row_start_ts = self.pending_utterance_start_ts if self.pending_utterance_start_ts > 0 else user_start_ts
            self.user_bot_latencies.append(
                {
                    "sequence_id": sequence_id,
                    "user_start_s": row_start_ts if row_start_ts > 0 else None,
                    "user_first_start_s": row_start_ts if row_start_ts > 0 else None,
                    "user_end_s": self._adjusted_user_stop_ts,
                    "agent_start_s": now_s,
                    "latency_ms": round(latency_ms, 2),
                }
            )
            # Answered: a later utterance whose start goes unstamped must not reuse this one.
            if self._last_user_start_ts == user_start_ts and not self.callee_speaking:
                self._last_user_start_ts = -1
            self._adjusted_user_stop_ts = None
            self._pending_user_start_ts = -1
            self.pending_utterance_start_ts = -1
        else:
            # Tool-call follow-up or any agent response without a preceding user turn
            # in this sequence (e.g. seq=5 after a tool call consumed seq=4's user timing).
            # Record agent_start_s so agent_speech_start appears in the progression.
            self.user_bot_latencies.append(
                {
                    "sequence_id": sequence_id,
                    "user_start_s": None,
                    "user_first_start_s": None,
                    "user_end_s": None,
                    "agent_start_s": now_s,
                    "latency_ms": None,
                }
            )

        logger.info(f"Agent speech started (sequence_id={sequence_id})")

    def on_agent_speech_ended(self) -> None:
        """Agent audio stopped by now: queued audio was cleared."""
        self._finalize_agent_speaking_session()

    def on_agent_audio_fully_played(self, sequence_id: int, ts: float) -> None:
        """Record when the telephony provider ACKed the last audio mark for a sequence.

        Called from final_chunk_played_observer via task_manager when is_final_chunk
        mark is received back. This is the actual end of audio playback at the caller's
        phone — more accurate than the TTS stream end (much earlier than real playback end).
        """
        for entry in reversed(self.user_bot_latencies):
            if entry.get("sequence_id") == sequence_id:
                entry["agent_end_s"] = ts
                logger.info(f"Recorded agent audio fully played: sequence_id={sequence_id}")
                return

    def _finalize_agent_speaking_session(self) -> None:
        """Close the agent speaking window at its playback end, or now if the audio was cut before that."""
        if self._agent_speaking_start_time <= 0:
            return
        duration_ms = self.agent_window_ms(time.time())
        self._total_agent_speaking_ms += duration_ms
        if duration_ms > self.longest_agent_monologue_ms:
            self.longest_agent_monologue_ms = duration_ms
        self._agent_speaking_start_time = -1
        self.agent_speaking_end_ts = -1
        logger.info(f"Agent speaking session closed: {duration_ms:.0f}ms")

    def agent_window_ms(self, now_s: float) -> float:
        """Played length of the open agent speaking window: up to its playback end, never past now_s."""
        if self._agent_speaking_start_time <= 0:
            return 0.0
        end_s = min(self.agent_speaking_end_ts, now_s) if self.agent_speaking_end_ts > 0 else now_s
        return max(0.0, end_s - self._agent_speaking_start_time) * 1000

    def on_successful_response_delivered(self, sequence_id: Optional[int] = None) -> None:
        """Agent delivered a full response after an interruption — counts as recovery."""
        if sequence_id is not None:
            self.retire_sequence_id(sequence_id)

        if not self._awaiting_recovery:
            return

        self.barge_in_recovery_count += 1
        self._awaiting_recovery = False

        for event in reversed(self.interruption_events):
            if not event["recovery_completed"]:
                event["recovery_completed"] = True
                break

        logger.info(f"Barge-in recovery confirmed — barge_in_recovery_count={self.barge_in_recovery_count}")

    # ── Stats output ──────────────────────────────────────────────────────────

    def get_interruption_stats(self, call_start_ms: float) -> Dict:
        """Return call-level interruption stats for latency_dict.
        Timestamps converted from epoch seconds to ms relative to call_start_ms.
        """
        total = self.user_interrupted_agent_count + self.agent_interrupted_user_count

        recovery_rate: Optional[float] = None
        if self.user_interrupted_agent_count > 0:
            recovery_rate = round(self.barge_in_recovery_count / self.user_interrupted_agent_count * 100, 1)

        events = []
        for e in self.interruption_events:
            entry: Dict = {
                "type": e["type"],
                "recovery_completed": e["recovery_completed"],
                "asr_turn_id": e.get("asr_turn_id"),
            }
            if e.get("user_start_s") is not None:
                entry["user_start_ms"] = round(e["user_start_s"] * 1000 - call_start_ms, 2)
            if e.get("user_end_s") is not None:
                entry["user_end_ms"] = round(e["user_end_s"] * 1000 - call_start_ms, 2)
            if "user_start_ms" in entry and "user_end_ms" in entry:
                entry["user_duration_ms"] = round(entry["user_end_ms"] - entry["user_start_ms"], 2)
            events.append(entry)

        # Snapshot agent_ms including any still-open session, cut at now (the call may end mid-playback)
        open_window_ms = self.agent_window_ms(time.time())
        agent_ms = self._total_agent_speaking_ms + open_window_ms

        # Snapshot user_ms including any still-open session (mid-speech hangup)
        user_ms = self._total_user_speaking_ms
        if self.callee_speaking and self.callee_speaking_start_time > 0:
            user_ms += (time.time() - self.callee_speaking_start_time) * 1000

        total_speaking_ms = agent_ms + user_ms

        talk_to_listen_ratio: Optional[float] = None
        if total_speaking_ms > 0:
            talk_to_listen_ratio = round(agent_ms / total_speaking_ms * 100, 1)

        return {
            "user_interrupted_agent_count": self.user_interrupted_agent_count,
            "agent_interrupted_user_count": self.agent_interrupted_user_count,
            "total_interruptions": total,
            "barge_in_recovery_count": self.barge_in_recovery_count,
            "barge_in_recovery_rate": recovery_rate,  # Hamming benchmark: >90% good, <80% critical
            "interruption_events": events,
            "agent_speaking_ms": round(agent_ms),
            "user_speaking_ms": round(user_ms),
            "talk_to_listen_ratio": talk_to_listen_ratio,
            "longest_agent_monologue_ms": round(max(self.longest_agent_monologue_ms, open_window_ms)),
        }

    # ── Sequence management ───────────────────────────────────────────────────

    def invalidate_pending_responses(self) -> None:
        """Invalidates all pending audio by resetting sequence_ids."""
        self.sequence_ids = {-1}
        logger.info("Pending responses invalidated")

    def revalidate_sequence_id(self, sequence_id: int) -> None:
        """Re-adds a sequence ID after invalidation when a new response's
        sequence_id was already allocated by __get_updated_meta_info."""
        self.sequence_ids.add(sequence_id)
        logger.info(f"Re-validated sequence_id={sequence_id}")

    def get_next_sequence_id(self) -> int:
        """Generates and registers a new sequence ID."""
        self.curr_sequence_id += 1
        self.sequence_ids.add(self.curr_sequence_id)
        return self.curr_sequence_id

    def retire_sequence_id(self, sequence_id: Optional[int]) -> None:
        """Retire a completed sequence so it no longer counts as pending."""
        if sequence_id is None or sequence_id == -1:
            return
        if sequence_id in self.sequence_ids:
            self.sequence_ids.discard(sequence_id)
            logger.info(f"Retired sequence_id={sequence_id}")

    # ── Delay logic ───────────────────────────────────────────────────────────

    def should_delay_output(self, welcome_message_played: bool) -> Tuple[bool, float]:
        """Returns (should_delay, sleep_duration) for incremental delay logic."""
        if not welcome_message_played:
            return False, 0
        return self._check_delay()

    def _check_delay(self) -> Tuple[bool, float]:
        """Check if output should be delayed based on interim result timing."""
        if self.time_since_first_interim_result == -1:
            return False, 0

        elapsed = (time.time() * 1000) - self.time_since_first_interim_result
        if elapsed < self.required_delay_before_speaking:
            return True, 0.1

        return False, 0

    def update_required_delay(self, history_length: int) -> None:
        """Updates delay based on conversation progress (adds delay after first 2 turns)."""
        if history_length > 2:
            self.required_delay_before_speaking = self.incremental_delay
        else:
            self.required_delay_before_speaking = 0

    def reset_delay_for_speech_final(self, history_length: int) -> None:
        """Resets delay variables when speech_final is received."""
        self.time_since_first_interim_result = -1
        if history_length > 2:
            self.required_delay_before_speaking = max(self.minimum_wait_duration - self.incremental_delay, 0)
        else:
            self.required_delay_before_speaking = 0

    # ── State queries ─────────────────────────────────────────────────────────

    def is_user_speaking(self) -> bool:
        """Returns True if user is currently speaking."""
        return self.callee_speaking

    def note_ignored_interim(self, user_start_ts_wall: Optional[float] = None) -> None:
        """An interim too short to barge in arrived over agent audio: the earliest sign the caller started.
        Stamps the utterance's start without marking the caller as speaking, so the barge-in gate is unchanged."""
        if self.first_ignored_interim_ts <= self.last_speech_ended_ts:
            self.first_ignored_interim_ts = time.time()
        self.stamp_user_start(user_start_ts_wall, self.first_ignored_interim_ts)

    def get_barge_in_onset(self, user_start_ts_wall: Optional[float] = None) -> Optional[float]:
        """When the caller began talking over the agent in the current utterance, None if unknown.
        No candidate is earlier than the speech, so the earliest is closest; any from before
        the caller's last speech end belongs to an earlier utterance and is dropped."""
        candidates = [
            ts
            for ts in (user_start_ts_wall, self.first_ignored_interim_ts)
            if ts is not None and ts > 0 and ts > self.last_speech_ended_ts
        ]
        return min(candidates) if candidates else None

    def is_valid_sequence(self, sequence_id: int) -> bool:
        """Returns True if sequence_id is still valid."""
        return sequence_id in self.sequence_ids

    def get_turn_id(self) -> int:
        """Returns current turn ID."""
        return self.turn_id

    def note_user_liveness(self, transcript: str = "") -> None:
        """Record that an interim arrived, whether or not this turn acts on it. An unchanged
        transcript is the ASR re-emitting, not new speech, so it must not refresh liveness."""
        if transcript and transcript == self.last_interim_text:
            return
        self.last_interim_text = transcript
        self.last_interim_ts = time.time()

    def user_speech_staleness_s(self) -> float:
        """Seconds since the last new speech, or since speech start if none yet, -1 when not speaking."""
        if not self.callee_speaking:
            return -1
        anchor = max(self.last_interim_ts, self.callee_speaking_start_time)
        return time.time() - anchor if anchor > 0 else -1

    def get_user_speaking_duration(self) -> float:
        """Returns how long user has been speaking in seconds."""
        if not self.callee_speaking or self.callee_speaking_start_time < 0:
            return 0
        return time.time() - self.callee_speaking_start_time

    def get_time_since_utterance_end(self) -> float:
        """Returns time since UtteranceEnd in milliseconds, or -1 if none."""
        if self.utterance_end_time == -1:
            return -1
        return (time.time() * 1000) - self.utterance_end_time

    def reset_utterance_end_time(self) -> None:
        """Resets utterance end time, typically when user continues speaking."""
        self.utterance_end_time = -1
        logger.info("Utterance end time reset")

    def has_pending_responses(self) -> bool:
        """Returns True if there are pending audio responses."""
        return len(self.sequence_ids) > 1

    def has_pending_responses_excluding(self, sequence_id: Optional[int]) -> bool:
        """Returns True if there are pending audio responses other than the supplied sequence_id."""
        active_ids = {sid for sid in self.sequence_ids if sid != -1}
        if sequence_id is not None:
            active_ids.discard(sequence_id)
        return len(active_ids) > 0

    def set_first_interim_for_immediate_response(self) -> None:
        """Sets first interim timestamp to allow immediate response."""
        self.time_since_first_interim_result = (time.time() * 1000) - 1000
