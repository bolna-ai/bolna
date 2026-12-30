import asyncio
import json
import time
from contextlib import contextmanager

from bolna.enums import ChatRole
from bolna.helpers.logger_config import configure_logger

logger = configure_logger(__name__)

TRANSCRIPT_MODES = ("final", "interim")
SPOKEN_ROLES = (ChatRole.USER, ChatRole.ASSISTANT)
POLL_S = 0.25
INTERIM_TTL_S = 10.0
HEARD_GRACE_S = 2.0
CALLER_INTERIM = "caller"
# FreeSWITCH drops a client event over 16 KB; this limits the JSON-escaped text, leaving room for the envelope.
MAX_TEXT_BYTES = 12000


def reply_interim_key(response_uid) -> tuple:
    return ("reply", response_uid)


def interim_key(message: dict):
    """The interim line a newly saved row takes over: the caller's, or its reply's (by response_uid)."""
    if message.get("role") == ChatRole.USER:
        return CALLER_INTERIM
    if message.get("role") == ChatRole.ASSISTANT and message.get("response_uid") is not None:
        return reply_interim_key(message["response_uid"])
    return None


def _json_text_bytes(text: str) -> int:
    # send_client_event uses json.dumps with its default ASCII escaping.
    # Exclude the surrounding quotes, which belong to the event envelope.
    return len(json.dumps(text)) - 2


def fit_text(text: str) -> str:
    if len(text) <= MAX_TEXT_BYTES and _json_text_bytes(text) <= MAX_TEXT_BYTES:
        return text

    # Reserve space for the escaped ellipsis, then find the longest prefix
    # that fits. Slice by character rather than by encoded byte so we never
    # cut through a Unicode character or a JSON escape.
    suffix = "…"
    budget = MAX_TEXT_BYTES - _json_text_bytes(suffix)
    low, high = 0, min(len(text), budget)
    while low < high:
        mid = (low + high + 1) // 2
        if _json_text_bytes(text[:mid]) <= budget:
            low = mid
        else:
            high = mid - 1
    return text[:low].rstrip() + suffix


def transcript_line(message: dict) -> tuple[str, str] | None:
    """(role, text) for a row the call log transcript shows (format_messages' filter), else None."""
    role, content = message.get("role"), message.get("content")
    if role not in SPOKEN_ROLES or message.get("exclude_from_transcript"):
        return None
    if not isinstance(content, str) or not content.strip():
        return None
    return ChatRole(role).value, content.strip()


class TranscriptEvents:
    """The transcript lines added, changed or removed since the last diff, as client events."""

    def __init__(self, clock=time.monotonic):
        # keyed by id(message): keeping the message stops that id from being reused
        self.rows = {}
        self.last_line_id = 0
        self.seq = 0
        self.clock = clock
        self.interims = {}
        self.dropped = []
        # a late sentence of an already saved reply must not start a new line
        self.claimed = set()
        self.hold = lambda message: False
        self.held_text = {}

    def set_interim(self, key, role: str, text: str):
        """A line still being spoken; each diff() sends its latest text until a saved row takes it over."""
        if key in self.claimed:
            return
        interim = self.interims.get(key)
        if interim is None:
            self.last_line_id += 1
            interim = self.interims[key] = {"id": self.last_line_id, "role": role, "sent_text": None}
        interim["text"] = text
        interim["updated"] = self.clock()

    def touch(self, key):
        """An interim line still being spoken, unchanged: it must not expire."""
        if key in self.interims:
            self.interims[key]["updated"] = self.clock()

    def interim_text(self, key) -> str | None:
        interim = self.interims.get(key)
        return interim["text"] if interim else None

    def drop_interim(self, key):
        """This interim line won't become a line, e.g. a reply cancelled before it played."""
        interim = self.interims.pop(key, None)
        if interim and interim["sent_text"] is not None:
            self.dropped.append(interim)

    def diff(self, messages: list[dict]) -> list[dict]:
        visible = {}
        for message in messages:
            line = transcript_line(message)
            if line:
                visible[id(message)] = (message, *line)
        events = []
        for key in [key for key in self.rows if key not in visible]:
            _, line_id, role, _ = self.rows.pop(key)
            events.append(self._event(line_id, role, removed=True))
        for key in [key for key in self.held_text if key not in visible]:
            del self.held_text[key]
        for key, (message, role, text) in visible.items():
            row = self.rows.get(key)
            if row is None and self.hold(message):
                self.held_text.setdefault(key, text)
                continue
            if row is None:
                claim = interim_key(message)
                if claim is not None and claim != CALLER_INTERIM:
                    self.claimed.add(claim)
                interim = self.interims.pop(claim, None)
                if interim is None:
                    self.last_line_id += 1
                line_id = interim["id"] if interim else self.last_line_id
                self.rows[key] = [message, line_id, role, text]
                saved = self.held_text.pop(key, None)
                cut = {"interrupted": True} if saved is not None and len(text) < len(saved) else {}
                events.append(self._event(line_id, role, text=text, **cut))
            elif row[3] != text:
                # sync_history trims a reply to what the caller heard, so a shorter agent line was cut off
                cut = {"interrupted": True} if role == ChatRole.ASSISTANT.value and len(text) < len(row[3]) else {}
                row[3] = text
                events.append(self._event(row[1], role, text=text, **cut))
        return events + self._interim_events()

    def _interim_events(self) -> list[dict]:
        now = self.clock()
        events = [self._event(interim["id"], interim["role"], removed=True) for interim in self.dropped]
        self.dropped.clear()
        for key, interim in list(self.interims.items()):
            if now - interim["updated"] >= INTERIM_TTL_S:
                del self.interims[key]
                if interim["sent_text"] is not None:
                    events.append(self._event(interim["id"], interim["role"], removed=True))
            elif interim["text"] != interim["sent_text"]:
                interim["sent_text"] = interim["text"]
                events.append(self._event(interim["id"], interim["role"], text=interim["text"], interim=True))
        return events

    def _event(self, line_id: int, role: str, **fields) -> dict:
        self.seq += 1
        if "text" in fields:
            fields["text"] = fit_text(fields["text"])
        return {
            "type": "transcript",
            "seq": self.seq,
            "id": line_id,
            "role": role,
            **fields,
            "ts": int(time.time() * 1000),
        }


class LiveTranscript:
    """A FreeSWITCH web call's transcript, sent to the app as client events. Interim mode adds the caller's words
    while they speak and the playing reply's line, grown from what the caller has heard of it."""

    def __init__(self, mode, history, input_handler, output_handler, marks, complete_words):
        self.interim = mode == "interim"
        self.history = history
        self.input = input_handler
        self.output = output_handler
        self.marks = marks
        self.complete_words = complete_words
        self.events = TranscriptEvents()
        self.playing_uid = None
        self.playing_since = 0.0
        self.cut_pending = False
        self.replies = {}
        if self.interim:
            self.events.hold = self._held

    async def run(self):
        # polling, unlike a hook on history edits, also sees rows edited in place
        try:
            while True:
                await self._send_changes()
                await asyncio.sleep(POLL_S)
        except asyncio.CancelledError:
            # the hangup message lands just before the call ends, inside one tick
            await self._send_changes()
            raise

    async def _send_changes(self):
        try:
            self._grow_playing_reply()
            for event in self.events.diff(self.history.messages):
                if not await self.output.send_client_event(event):
                    continue
                # no text in the log: it is the caller's speech
                (logger.debug if event.get("interim") else logger.info)(
                    "client event: transcript id=%s seq=%s role=%s removed=%s interrupted=%s chars=%s",
                    event["id"],
                    event["seq"],
                    event["role"],
                    event.get("removed", False),
                    event.get("interrupted", False),
                    len(event.get("text", "")),
                )
        except Exception as e:
            logger.error(f"client events: transcript diff failed: {e}", exc_info=True)

    def caller_speaking(self, text, transcriber):
        """The caller's words while they speak; their next saved line takes this line over."""
        if not self.interim:
            return
        # this turn's finalized segments come first, and may already include the one being reported
        if hasattr(transcriber, "transcribers") and hasattr(transcriber, "active_label"):
            transcriber = transcriber.transcribers.get(transcriber.active_label, transcriber)
        done = getattr(transcriber, "final_transcript", "")
        done = done.strip() if isinstance(done, str) else ""
        text = (text or "").strip()
        spoken = done if text and done.endswith(text) else f"{done} {text}".strip()
        if spoken:
            self.events.set_interim(CALLER_INTERIM, ChatRole.USER.value, spoken)

    def reply_text(self, meta_info, text):
        """A plain reply's text as it goes to TTS, for marks that carry none (see heard_so_far)."""
        response_uid, sequence_id = meta_info.get("response_uid"), meta_info.get("sequence_id")
        if not self.interim or response_uid is None or sequence_id in (None, -1) or meta_info.get("message_category"):
            return
        if not isinstance(text, str) or not text.strip():
            return
        reply = self.replies.setdefault(response_uid, ["", set()])
        reply[0] = f"{reply[0]} {text.strip()}".strip()
        reply[1].add(sequence_id)

    def reply_playing(self, meta_info):
        """A plain reply's audio just went out; any other audio (filler, welcome) ends the previous one."""
        response_uid = None if meta_info.get("message_category") else meta_info.get("response_uid")
        if self.interim and response_uid != self.playing_uid:
            self.playing_uid, self.playing_since = response_uid, time.time()

    @contextmanager
    def interruption(self):
        """Around a barge-in's cleanup: playback stops before sync_history trims the reply, so its line stays
        interim until then; a reply the trim kept no row for was never heard, so its line goes."""
        self.cut_pending = True
        try:
            yield
        finally:
            self.cut_pending = False
            if self.interim:
                self._forget_cut_reply()

    def heard_so_far(self, response_uid):
        """What the caller has heard of a reply: its ACKed text when the marks carry text, else the played share
        of its audio applied to its text (streaming TTS put text only on a request's closing mark)."""
        for store in (getattr(self.input, "response_heard_by_response", None), self.marks.heard_text_by_response):
            heard = (store or {}).get(response_uid)
            if heard and heard.strip():
                return heard.strip()
        text, sequences = self.replies.get(response_uid, ("", ()))
        per_sequence = self.marks._mark_stats.per_sequence
        stats = [per_sequence.get(seq) for seq in sequences]
        stats = [stat for stat in stats if stat and stat.first_sent_ts and stat.total_audio_duration > 0]
        if not text or not stats:
            return ""
        played = time.time() - min(stat.first_sent_ts for stat in stats)
        share = min(1.0, played / sum(stat.total_audio_duration for stat in stats))
        return self.complete_words(text[: int(len(text) * share)])

    def _reply_in_play(self):
        return self.interim and self.playing_uid is not None and self.input.is_audio_being_played_to_user()

    def _held(self, message):
        """A saved reply still playing stays an interim line until its audio has played out or been cut off."""
        response_uid = message.get("response_uid")
        if message.get("role") != ChatRole.ASSISTANT or response_uid is None or response_uid != self.playing_uid:
            return False
        if self.cut_pending:
            return True
        # a TTS whose marks carry no text never reports what was heard: its line goes out whole after a grace period
        return self.input.is_audio_being_played_to_user() and (
            bool(self.heard_so_far(response_uid)) or time.time() - self.playing_since < HEARD_GRACE_S
        )

    def _grow_playing_reply(self):
        if not self._reply_in_play():
            return
        heard = self.heard_so_far(self.playing_uid)
        key = reply_interim_key(self.playing_uid)
        shown = self.events.interim_text(key)
        # the played-share estimate can run ahead while audio is still arriving, so a line only grows
        if heard and (shown is None or len(heard) > len(shown)):
            self.events.set_interim(key, ChatRole.ASSISTANT.value, heard)
        else:
            self.events.touch(key)

    def _forget_cut_reply(self):
        response_uid, self.playing_uid = self.playing_uid, None
        if response_uid is not None and not any(m.get("response_uid") == response_uid for m in self.history.messages):
            self.events.drop_interim(reply_interim_key(response_uid))
            self.replies.pop(response_uid, None)
