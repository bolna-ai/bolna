"""One-shot renders of fixed agent lines in a call's wire format, and the clips a process keeps in memory."""

import asyncio
import time
from collections import OrderedDict, deque

from bolna.constants import WEBCALL_TTS_SAMPLE_RATE
from bolna.helpers.logger_config import configure_logger
from bolna.helpers.utils import (
    audio_to_mulaw8k,
    audio_to_pcm,
    get_raw_audio_bytes,
    mp3_bytes_to_pcm,
    pcm_to_ulaw,
    store_raw_audio_bytes,
)

logger = configure_logger(__name__)

# Stored clip bytes a worker process keeps across calls, least recently played evicted first.
CLIP_MEMORY_BYTES = 32 * 1024 * 1024
# Reply clip loads kept to judge whether waiting for one pays off.
RECENT_LOADS = 20
# Spoken length per character outside which a render is a bad take, not a clip worth storing.
MIN_SECONDS_PER_CHAR = 0.03
MAX_SECONDS_PER_CHAR = 0.2
# Wire audio per message when a clip is played, so no transport gets one oversized frame.
CLIP_PIECE_SECONDS = 1.0
RENDER_TIMEOUT_S = 30


class ClipMemory:
    """Stored clips a worker process holds across calls, the loads bringing more in, and the reply clips listed."""

    def __init__(self, max_bytes=CLIP_MEMORY_BYTES):
        self.max_bytes = max_bytes
        self._clips: OrderedDict[str, bytes] = OrderedDict()
        self._bytes = 0
        # Each load in flight, with when it started.
        self._loads: dict[str, tuple[asyncio.Task, float]] = {}
        # The reply clips stored under each prefix, as last listed.
        self.manifests: dict = {}
        # Whether each recent reply clip load finished in time to be waited for.
        self.recent_loads_fast: deque[bool] = deque(maxlen=RECENT_LOADS)

    def recall(self, key):
        """Clip bytes held for key, or None."""
        clip = self._clips.get(key)
        if clip is not None:
            self._clips.move_to_end(key)
        return clip

    def remember(self, key, clip):
        """Hold clip for key, replacing any clip held for it."""
        self.forget(key)
        self._clips[key] = clip
        self._bytes += len(clip)
        while self._bytes > self.max_bytes and len(self._clips) > 1:
            evicted_key, evicted = self._clips.popitem(last=False)
            self._bytes -= len(evicted)
            logger.info(f"Evicted clip {evicted_key} ({len(evicted)} bytes) to keep clip memory under {self.max_bytes}")

    def forget(self, key):
        clip = self._clips.pop(key, None)
        if clip is not None:
            self._bytes -= len(clip)

    def load(self, key, loader):
        """(task, started) running loader to bring key in, shared by every caller while it runs."""
        entry = self._loads.get(key)
        if entry is None:
            task = asyncio.create_task(loader())
            task.add_done_callback(lambda _: self._loads.pop(key, None))
            entry = self._loads[key] = (task, time.perf_counter())
        return entry


# The clip memory a worker process shares across its calls.
clip_memory = ClipMemory()


def wire_seconds(audio, mulaw_wire):
    return len(audio) / 8000 if mulaw_wire else len(audio) / (2 * WEBCALL_TTS_SAMPLE_RATE)


def plausible_length(seconds, text):
    return MIN_SECONDS_PER_CHAR * len(text) <= seconds <= MAX_SECONDS_PER_CHAR * len(text) + 1.0


def clip_pieces(clip, mulaw_wire):
    """The clip cut into transport-sized pieces on sample boundaries."""
    size = int(CLIP_PIECE_SECONDS * (8000 if mulaw_wire else 2 * WEBCALL_TTS_SAMPLE_RATE))
    return [clip[i : i + size] for i in range(0, len(clip), size)]


def mp3_clip_to_wire(mp3, mulaw_wire):
    """Decode a stored MP3 clip into the wire format; raises when it is not MP3. Blocking, so run it off the event loop."""
    if mulaw_wire:
        return pcm_to_ulaw(mp3_bytes_to_pcm(mp3, target_sample_rate=8000))
    return mp3_bytes_to_pcm(mp3, target_sample_rate=WEBCALL_TTS_SAMPLE_RATE)


def convert_clip(synth, audio, mulaw_wire):
    """Decode a one-shot render into the wire format. Blocking, so run it off the event loop."""
    kwargs = {
        "rate_hint": getattr(synth, "sampling_rate", 0) or getattr(synth, "sample_rate", 0) or 8000,
        "format_hint": getattr(synth, "format", "") or "",
    }
    if mulaw_wire:
        clip = audio_to_mulaw8k(audio, **kwargs)
    else:
        clip = audio_to_pcm(audio, target_sample_rate=WEBCALL_TTS_SAMPLE_RATE, **kwargs)
    if clip is None:
        logger.error(
            f"{synth.__class__.__name__} clip is a compressed container pydub can't decode into "
            f"{'mulaw' if mulaw_wire else 'pcm'}, skipping"
        )
    return clip


async def render_clip(synth, text, mulaw_wire):
    """Render text as one wire-format clip, or None when nothing usable comes back."""
    # Under ~50ms is a failed one-shot returning a sentinel, not a clip.
    min_clip_bytes = 400 if mulaw_wire else 2400
    clip = None
    # Prefer a native one-shot in the wire format when the provider offers it.
    if mulaw_wire:
        telephony_one_shot = getattr(synth, "synthesize_telephony_clip", None)
        if telephony_one_shot is not None:
            clip = await telephony_one_shot(text)
    else:
        pcm_one_shot = getattr(synth, "synthesize_pcm_clip", None)
        if pcm_one_shot is not None:
            clip = await pcm_one_shot(text, WEBCALL_TTS_SAMPLE_RATE)
    # Before the fallback, so synthesize() still gets its turn.
    if clip and len(clip) < min_clip_bytes:
        logger.warning(f"{synth.__class__.__name__} one-shot returned {len(clip)}B, falling back to synthesize()")
        clip = None
    if not clip:
        audio = await synth.synthesize(text)
        if not audio:
            return None
        # pydub decode shells out to ffprobe/ffmpeg, so keep it off the event loop.
        clip = await asyncio.to_thread(convert_clip, synth, audio, mulaw_wire)
    if clip and len(clip) < min_clip_bytes:
        logger.error(f"{synth.__class__.__name__} clip is {len(clip)}B, discarding")
        return None
    return clip


def load_fixed_line_clip(memory, synth, text, key, mulaw_wire, storage):
    """Bring a fixed line's clip into memory in the background: read it from the store, or render and store it."""
    memory.load(key, lambda: _load_or_render(memory, synth, text, key, mulaw_wire, storage))


async def _load_or_render(memory, synth, text, key, mulaw_wire, storage):
    try:
        clip = await get_raw_audio_bytes(key, **storage)
        if not clip:
            clip = await asyncio.wait_for(render_clip(synth, text, mulaw_wire), RENDER_TIMEOUT_S)
            if not clip:
                return
            seconds = wire_seconds(clip, mulaw_wire)
            if not plausible_length(seconds, text):
                logger.error(f"Fixed-line clip {key} is {seconds:.2f}s for {len(text)} chars, not storing it")
                return
            try:
                stored = await store_raw_audio_bytes(clip, key, **storage)
            except Exception as e:
                logger.error(f"Could not store fixed-line clip {key}, playing it from this process only: {e}")
            else:
                if stored:
                    logger.info(f"Stored fixed-line clip {key} ({len(clip)} bytes)")
                elif stored is None:
                    logger.info(
                        f"Fixed-line clip {key} is being stored by another process, reading it on the next play"
                    )
                    return
                else:
                    # Every process plays the take stored first, and its own only while that one cannot be read.
                    stored_take = await get_raw_audio_bytes(key, **storage)
                    logger.info(
                        f"Fixed-line clip {key} was stored by another process first, "
                        f"{'playing that take' if stored_take else 'could not read it, playing this one'}"
                    )
                    clip = stored_take or clip
        memory.remember(key, clip)
    except Exception as e:
        logger.error(f"Could not load or render fixed-line clip {key}: {e}")
