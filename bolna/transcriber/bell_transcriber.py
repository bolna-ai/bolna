"""Bell (Rabel Labs) around a streaming transcriber: the speculative reply starts on Bell's guess at the caller's words.

Provider ``bell`` runs one of the streaming transcribers here (Deepgram unless ``bell_config.transcriber`` names another)
exactly as it runs on its own, with its own config and key; every packet it sends reaches the call as it was sent. Its
words also go to Rabel's API as the caller speaks. When Bell guesses the rest of the turn, the call gets the same
``eager_end_of_turn`` packet Deepgram Flux sends, so task_manager starts its speculative LLM on the guess while the
caller is still talking (its audio waits while the caller speaks, as for Flux). At the turn's final transcript:

- the final words are the guess (ignoring case and punctuation): the final carries ``was_eager`` and the speculative
  reply is used;
- they are not: ``turn_resumed`` goes first, which cancels the speculative reply and its history row, and the final
  is answered as without Bell.

A guess the caller's next words no longer agree with is withdrawn the same way at once, and a newer guess may follow.

Fails open: no key (``RABEL_API_KEY``), a key the API refuses, the API down, slow or closing, a wrapped transcriber that
already sends eager ends of turn (Flux, the Realtime transcriber), or a non-streaming one, and Bell sends nothing: the
call runs exactly as with the wrapped transcriber alone. One line is logged for each kind of failure; one line with
the call's counts (numbers only, no words) when the transcriber closes.
"""

import asyncio
import json
import os
import re
import time
from importlib.metadata import PackageNotFoundError, version

import websockets
from websockets.exceptions import InvalidStatus

from bolna.helpers.logger_config import configure_logger
from bolna.helpers.utils import create_ws_data_packet

from .deepgram_transcriber import DeepgramTranscriber

logger = configure_logger(__name__)

RABEL_API_URL = "wss://api.rabellabs.com/v1/conversation"
DEFAULT_AGENT = "default"
HOOKUP = "bolna-bell/0.1.0"

_AGENT_NAME = re.compile(r"^[a-z0-9_-]{1,64}$")
# Refusals that retrying cannot change: Bell stays off for the call. Others are retried on the back-off.
_STOP_STATUSES = {400, 401, 402, 404, 409}
_BACKOFF_S = (1.0, 2.0, 4.0, 8.0, 16.0, 30.0)
_CONNECT_TIMEOUT_S = 2.0
# A guess later than this after the words it answers is dropped: the turn has moved on.
_ANSWER_TIMEOUT_S = 0.5
_PING_INTERVAL_S = 5.0
_LIVENESS_TIMEOUT_S = 15.0


def _words(text):
    """A turn's words, ignoring case and punctuation, as Rabel's API compares a guess with the final words."""
    return tuple(re.sub(r"[^\w\s]", "", (text or "").lower()).split())


def _ws_url(url):
    url = url.rstrip("/")
    if url.startswith("https://"):
        url = "wss://" + url[len("https://") :]
    elif url.startswith("http://"):
        url = "ws://" + url[len("http://") :]
    if not url.endswith("/v1/conversation"):
        url += "/v1/conversation"
    return url


def _bolna_version():
    try:
        return version("bolna")
    except PackageNotFoundError:
        return "unknown"


def _config_dict(config):
    if config is None:
        return {}
    if hasattr(config, "model_dump"):
        return config.model_dump()
    return dict(config)


class _Refused(Exception):
    def __init__(self, message):
        super().__init__(message.get("status"))
        self.message = message


class _Tap:
    """The wrapped transcriber's output queue: each packet is read by Bell, then goes on to the queue it was meant for.

    Reads (``get``, ``empty``, ...) are the queue's own, so a pool forwarding this leg's output sees the same queue.
    """

    def __init__(self, queue, bell):
        self.queue = queue
        self._bell = bell

    def put_nowait(self, packet):
        for p in self._bell._bell_read(packet):
            self.queue.put_nowait(p)

    async def put(self, packet):
        for p in self._bell._bell_read(packet):
            await self.queue.put(p)

    def __getattr__(self, name):
        return getattr(self.queue, name)


class BellTranscriber:
    """Mixed in before the wrapped transcriber's class by :func:`with_bell`; every other behaviour is the wrapped one's.

    ``bell_config`` (see ``BellTranscriberConfig``): ``transcriber``, the provider Bell wraps; ``agent``, the name Bell
    learns for (lower-case letters, digits, ``-``, ``_``); ``min_chance``, how sure Bell must be before it guesses
    (0.67 to 0.99, unset for Bell's balanced setting); ``learn``, False for calls that teach Bell nothing. The key is
    ``rabel_api_key`` from the call's kwargs, else ``RABEL_API_KEY``; the API address ``RABEL_API_URL``, else Rabel's.
    """

    def __init__(self, telephony_provider, *args, bell_config=None, **kwargs):
        super().__init__(telephony_provider, *args, **kwargs)
        config = _config_dict(bell_config)
        self.bell_agent = config.get("agent") or DEFAULT_AGENT
        self.bell_min_chance = config.get("min_chance")
        self.bell_learn = config.get("learn") is not False
        self.bell_vendor = "/".join(str(p) for p in (config.get("transcriber"), kwargs.get("model")) if p)
        self._bell_key = kwargs.get("rabel_api_key") or os.getenv("RABEL_API_KEY", "")
        self._bell_url = _ws_url(os.getenv("RABEL_API_URL") or RABEL_API_URL)
        self.bell_stats = {
            "turns": 0,
            "turns_sent": 0,
            "guesses": 0,
            "eager_sent": 0,
            "kept": 0,
            "resumed": 0,
            "dropped": 0,
            "failures": {},
        }
        self._bell_conv = None
        self._bell_tasks = []
        self._bell_outbox = None
        self._bell_closed = True
        self._bell_reset_turn()

        self.bell_off = self._bell_why_off()
        if self.bell_off:
            self._bell_failure("off", f"Bell is off for this call: {self.bell_off}")
            return
        # What task_manager reads before it starts a speculative reply on an eager end of turn. Bell's API applies
        # min_chance itself, so the packet's confidence is never held to another threshold here.
        self.eager_end_of_turn = True
        self.eager_eot_threshold = None
        self._bell_queue = self.transcriber_output_queue
        self.transcriber_output_queue = _Tap(self._bell_queue, self)

    def _bell_why_off(self):
        if getattr(self, "is_flux_model", False) or getattr(type(self), "eager_end_of_turn", False):
            return "the wrapped transcriber sends eager ends of turn of its own"
        if not getattr(self, "stream", True):
            return "the wrapped transcriber does not stream"
        if getattr(self, "transcriber_output_queue", None) is None:
            return "the wrapped transcriber has no output queue"
        if not _AGENT_NAME.match(str(self.bell_agent)):
            return f"agent must be 1 to 64 lower-case letters, digits, '-' or '_', not {self.bell_agent!r}"
        if not self._bell_key:
            return "no Rabel API key (RABEL_API_KEY)"
        return None

    # ------------------------------------------------------------------ the wrapped transcriber's life

    async def run(self):
        self._bell_start()
        return await super().run()

    async def toggle_connection(self):
        try:
            return await super().toggle_connection()
        finally:
            await self._bell_stop(polite=True)

    async def cleanup(self):
        try:
            return await super().cleanup()
        finally:
            await self._bell_stop(polite=False)

    async def discard_open_turn(self):
        """A multilingual pool switching away drops the open turn: a guess still pending in it is withdrawn too."""
        try:
            return await super().discard_open_turn()
        finally:
            if self._bell_pending is not None:
                self._bell_queue.put_nowait(self._bell_resumed())
            if self._bell_in_turn:
                self._bell_reset_turn()

    # ------------------------------------------------------------------ the packets

    def _bell_read(self, packet):
        """The packets to pass on for one the wrapped transcriber sent: it, with Bell's own around it."""
        try:
            return self._bell_read_packet(packet)
        except Exception as e:  # noqa: BLE001 - Bell never stops a packet
            self._bell_failure("internal", f"Bell hit an error ({e!r}); the packet goes on")
            return [packet]

    def _bell_read_packet(self, packet):
        data = packet.get("data") if isinstance(packet, dict) else None
        kind = data.get("type") if isinstance(data, dict) else None
        out = []
        if kind == "interim_transcript_received":
            heard = self._bell_so_far(data.get("content") or "")
            if _words(heard):
                if not self._bell_in_turn:
                    self._bell_begin_turn(out)
                self._bell_heard = heard
                if self._bell_turn_conv is not None:
                    self._bell_heard_at.setdefault(heard, time.monotonic())
                    self._bell_send(self._bell_turn_conv, {"type": "heard", "text": heard})
                if self._bell_pending is not None and not self._bell_agrees(heard, self._bell_pending):
                    # The caller's words left the guess behind: its speculative reply is withdrawn now.
                    out.append(self._bell_resumed())
            out.append(packet)
        elif kind == "transcript":
            final = data.get("content") or ""
            if self._bell_pending is not None and _words(final) == _words(self._bell_pending):
                packet = {**packet, "data": {**data, "was_eager": True}}
                self.bell_stats["kept"] += 1
                self._bell_end_turn(final, "kept")
            else:
                if self._bell_pending is not None:
                    out.append(self._bell_resumed())
                self._bell_end_turn(final, "dropped" if self._bell_started else "none")
            out.append(packet)
        elif kind == "speech_ended" or (
            isinstance(packet, dict) and packet.get("data") == "transcriber_connection_closed"
        ):
            # A turn that ends with no final transcript (finalized to nothing, or the connection closed).
            if self._bell_pending is not None:
                out.append(self._bell_resumed())
            if self._bell_in_turn:
                self._bell_end_turn(self._bell_heard, "dropped" if self._bell_started else "none")
            out.append(packet)
        else:
            out.append(packet)
        return out

    def _bell_so_far(self, content):
        """The turn's words so far. Deepgram's interims carry only the words since its last is_final result; the
        results already final are in its ``final_transcript``."""
        if isinstance(self, DeepgramTranscriber) and isinstance(getattr(self, "final_transcript", None), str):
            return f"{self.final_transcript} {content}".strip()
        return content.strip()

    @staticmethod
    def _bell_agrees(heard, guess):
        h, g = _words(heard), _words(guess)
        if not h:
            return True
        # The last word heard may still be growing ("bal" on its way to "balance").
        return g[: len(h) - 1] == h[:-1] and len(g) >= len(h) and g[len(h) - 1].startswith(h[-1])

    def _bell_resumed(self):
        self._bell_pending = None
        self.bell_stats["resumed"] += 1
        return create_ws_data_packet({"type": "turn_resumed"}, self.meta_info)

    # ------------------------------------------------------------------ Bell's turn

    def _bell_reset_turn(self):
        self._bell_in_turn = False
        self._bell_turn_conv = None
        self._bell_heard = ""
        self._bell_heard_at = {}
        self._bell_pending = None
        self._bell_pending_at = None
        self._bell_started = 0

    def _bell_begin_turn(self, out):
        self._bell_reset_turn()
        self._bell_in_turn = True
        self.bell_stats["turns"] += 1
        conv = self._bell_conv
        # A turn goes to Bell only if its first words do: a conversation opened mid-turn waits for the next turn.
        self._bell_turn_conv = conv if conv is not None and conv.get("ready") else None
        if self._bell_turn_conv is not None:
            self.bell_stats["turns_sent"] += 1

    def _bell_end_turn(self, final, report):
        conv = self._bell_turn_conv
        if conv is not None and _words(final):
            message = {"type": "end_of_turn", "text": final.strip(), "guess": report}
            if report == "kept" and self._bell_pending_at is not None:
                message["head_start_ms"] = max(
                    0, min(round((time.monotonic() - self._bell_pending_at) * 1000), 3_600_000)
                )
            if self._bell_started > 1:
                message["dropped_before"] = self._bell_started - 1
            self._bell_send(conv, message)
        if report == "dropped":
            self.bell_stats["dropped"] += 1
        self._bell_reset_turn()

    async def _bell_on_guess(self, conv, m):
        self.bell_stats["guesses"] += 1
        text, heard, chance = m.get("text"), m.get("heard"), m.get("chance")
        if (
            not isinstance(text, str)
            or not _words(text)
            or (heard is not None and not isinstance(heard, str))
            or (chance is not None and (isinstance(chance, bool) or not isinstance(chance, (int, float))))
        ):
            self._bell_failure("wrong_data", "Bell sent a guess this transcriber cannot read; not used")
            return
        if not self._bell_in_turn or self._bell_turn_conv is not conv:
            return  # the turn it answers is over
        sent_at = self._bell_heard_at.get(heard) if heard is not None else None
        if sent_at is None and heard is not None:
            sent_at = next((t for h, t in self._bell_heard_at.items() if _words(h) == _words(heard)), None)
        if sent_at is not None and time.monotonic() - sent_at > _ANSWER_TIMEOUT_S:
            self._bell_failure("slow_answer", "a guess came after answer_timeout; not used")
            return
        guess = self._bell_written(text)
        if not self._bell_agrees(self._bell_heard, guess):
            return  # the caller's words have already left it behind
        if self._bell_pending is not None:
            if _words(self._bell_pending) == _words(guess):
                return
            self._bell_queue.put_nowait(self._bell_resumed())
        self._bell_pending = guess
        self._bell_pending_at = time.monotonic()
        self._bell_started += 1
        self.bell_stats["eager_sent"] += 1
        data = {"type": "eager_end_of_turn", "content": guess, "confidence": chance}
        self._bell_queue.put_nowait(create_ws_data_packet(data, self.meta_info))

    def _bell_written(self, text):
        """The guess as the transcriber writes the call's words: the words heard as it showed them, then Bell's."""
        heard, guess = self._bell_heard, _words(text)
        shown = heard.split()
        h = _words(heard)
        if h and guess[: len(h)] == h and len(shown) == len(h):
            return " ".join(shown + list(guess[len(h) :]))
        return " ".join(guess)

    # ------------------------------------------------------------------ the conversation with Rabel's API

    def _bell_start(self):
        if self.bell_off or not self._bell_closed:
            return
        self._bell_closed = False
        self._bell_outbox = asyncio.Queue()
        self._bell_tasks = [
            asyncio.create_task(self._bell_sender()),
            asyncio.create_task(self._bell_connection()),
        ]

    async def _bell_stop(self, polite):
        if self._bell_closed:
            return
        self._bell_closed = True
        if polite and self._bell_conv is not None and self._bell_outbox is not None:
            # The last turn's words, then a clean close: Bell learns from a call when it closes.
            try:
                await asyncio.wait_for(self._bell_outbox.join(), 1.0)
            except (asyncio.TimeoutError, TimeoutError):
                pass
        conv, self._bell_conv = self._bell_conv, None
        tasks, self._bell_tasks = self._bell_tasks, []
        for task in tasks:
            task.cancel()
        for task in tasks:
            try:
                await task
            except BaseException:  # noqa: BLE001 - cancelled, or already failed and logged
                pass
        if conv is not None:
            try:
                await asyncio.wait_for(conv["ws"].close(), 1.0)
            except Exception:  # noqa: BLE001
                pass
        s = self.bell_stats
        logger.info(
            f"Bell: {s['turns']} turns ({s['turns_sent']} sent), {s['guesses']} guesses, {s['eager_sent']} eager ends of "
            f"turn sent, {s['kept']} kept, {s['resumed']} withdrawn (turn_resumed)"
        )

    def _bell_send(self, conv, message):
        if self._bell_outbox is not None:
            self._bell_outbox.put_nowait((conv, message))

    async def _bell_sender(self):
        outbox = self._bell_outbox
        while True:
            conv, message = await outbox.get()
            try:
                if conv is self._bell_conv:
                    await asyncio.wait_for(conv["ws"].send(json.dumps(message)), _CONNECT_TIMEOUT_S)
            except Exception:  # noqa: BLE001 - the receiver sees the close and reopens
                if conv is self._bell_conv:
                    self._bell_conv = None
                    self._bell_failure("closed", "the Rabel API connection failed while sending; going on without Bell")
            finally:
                outbox.task_done()

    def _bell_hello(self):
        hello = {
            "type": "hello",
            "v": 3,
            "agent": self.bell_agent,
            "learn": self.bell_learn,
            "host": "bolna",
            "host_version": _bolna_version(),
            "hookup": HOOKUP,
        }
        if self.bell_min_chance is not None:
            hello["min_chance"] = self.bell_min_chance
        if self.bell_vendor:
            hello["vendor"] = self.bell_vendor
        return hello

    async def _bell_open(self):
        try:
            ws = await websockets.connect(
                self._bell_url,
                additional_headers={"Authorization": f"Bearer {self._bell_key}"},
                open_timeout=None,
                ping_interval=_PING_INTERVAL_S,
                ping_timeout=_LIVENESS_TIMEOUT_S,
                close_timeout=1.0,
                max_size=2**20,
                user_agent_header=HOOKUP,
            )
        except InvalidStatus as e:
            body = {}
            try:
                body = json.loads(e.response.body or b"{}")
            except ValueError:
                pass
            raise _Refused({"status": e.response.status_code, **(body if isinstance(body, dict) else {})}) from None
        try:
            await ws.send(json.dumps(self._bell_hello()))
            m = json.loads(await ws.recv())
            if isinstance(m, dict) and m.get("type") == "error":
                raise _Refused(m)
            if not isinstance(m, dict) or m.get("type") != "ready":
                raise ValueError("the API's first answer was not ready")
            return {"ws": ws, "ready": True, "opened_at": time.monotonic(), "v": m.get("v")}
        except BaseException:
            try:
                await asyncio.wait_for(ws.close(), 0.5)
            except Exception:  # noqa: BLE001
                pass
            raise

    async def _bell_connection(self):
        attempt = 0
        while not self._bell_closed:
            try:
                conv = await asyncio.wait_for(self._bell_open(), _CONNECT_TIMEOUT_S)
            except _Refused as r:
                status = r.message.get("status")
                if isinstance(status, int) and status in _STOP_STATUSES:
                    self._bell_failure(
                        f"refused_{status}",
                        f"the Rabel API refused the conversation ({status}); Bell is off for this call",
                    )
                    return
                self._bell_failure(f"refused_{status}", f"the Rabel API refused the conversation ({status}); retrying")
                delay = max(
                    _BACKOFF_S[min(attempt, len(_BACKOFF_S) - 1)],
                    min(float(r.message.get("retry_after_s") or 0), 300.0),
                )
            except Exception as e:  # noqa: BLE001 - down, slow, a bad address
                self._bell_failure("down", f"could not reach the Rabel API ({type(e).__name__}); going on without Bell")
                delay = _BACKOFF_S[min(attempt, len(_BACKOFF_S) - 1)]
            else:
                self._bell_conv = conv
                await self._bell_receive(conv)
                if self._bell_conv is conv:
                    self._bell_conv = None
                if self._bell_closed:
                    return
                if time.monotonic() - conv["opened_at"] >= 30.0:
                    attempt = 0
                self._bell_failure("closed", "the Rabel API closed the conversation mid-call; going on without Bell")
                delay = _BACKOFF_S[min(attempt, len(_BACKOFF_S) - 1)]
            attempt += 1
            await asyncio.sleep(delay)

    async def _bell_receive(self, conv):
        try:
            async for raw in conv["ws"]:
                if self._bell_conv is not conv:
                    return
                try:
                    m = json.loads(raw)
                except ValueError:
                    continue
                if isinstance(m, dict) and m.get("type") == "guess":
                    try:
                        await self._bell_on_guess(conv, m)
                    except Exception as e:  # noqa: BLE001
                        self._bell_failure("internal", f"Bell hit an error on a guess ({e!r}); not used")
                # end_of_turn answers, pongs and message types this version does not know are ignored
        except websockets.ConnectionClosed:
            pass
        except Exception as e:  # noqa: BLE001
            self._bell_failure("closed", f"the Rabel API connection failed ({type(e).__name__}); going on without Bell")

    def _bell_failure(self, kind, line):
        """One line per kind of failure a call; repeats at DEBUG."""
        failures = self.bell_stats["failures"]
        failures[kind] = failures.get(kind, 0) + 1
        if failures[kind] == 1:
            logger.warning(line)
        else:
            logger.debug(line)


_WITH_BELL = {}


def with_bell(transcriber_class):
    """The transcriber class with Bell mixed in.

    Named after the class it wraps (``DeepgramTranscriberWithBell``), so code that reads a transcriber's class name,
    such as task_manager's regen-settle exclusion, treats it as the transcriber it wraps.
    """
    made = _WITH_BELL.get(transcriber_class)
    if made is None:
        made = type(
            f"{transcriber_class.__name__}WithBell", (BellTranscriber, transcriber_class), {"__module__": __name__}
        )
        _WITH_BELL[transcriber_class] = made
    return made
