"""Agent replies replayed from stored audio once the same line has played often enough on one voice."""

import asyncio
import json
import os
import struct
import time
from collections import deque
from dataclasses import dataclass, field

from bolna.constants import PREPROCESS_DIR
from bolna.helpers.logger_config import configure_logger
from bolna.helpers.tts_clips import forget_clip, plausible_length, recall_clip, remember_clip
from bolna.helpers.utils import (
    BUCKET_NAME,
    get_md5_hash,
    get_s3_file,
    list_s3_objects,
    put_s3_file_if,
    s3_file_version,
    store_file,
)

logger = configure_logger(__name__)

CACHE_ROOT = "tts_cache"
CLIP_SUFFIX = ".clip"
# How long a pod trusts its list of stored clips before listing the store again.
MANIFEST_REFRESH_S = 300
# How long a reply waits for a stored clip this process does not hold yet before synthesizing live.
MISS_WAIT_S = 0.1
# Clip loads that decide whether waiting pays off: a reply waits only while most of the latest ones beat MISS_WAIT_S.
RECENT_LOADS = 20


@dataclass
class Manifest:
    # Each stored clip within max age, with the version of its take: its ETag, or its file's mtime when local.
    keys: dict = field(default_factory=dict)
    loaded_at: float = 0.0
    loading: asyncio.Task | None = None


@dataclass
class Capture:
    """A live reply whose audio is kept so it can be stored if the line turns out to repeat."""

    object_key: str
    prefix: str
    text: str
    chunks: list = field(default_factory=list)
    audio_format: str | None = None
    wire_format: str | None = None
    # Its first audio came straight after the previous turn's end, so none of its opening went to another sequence.
    opened_its_turn: bool = False


_manifests: dict[str, Manifest] = {}
# Each clip load in flight, with the time after which a reply no longer waits for it.
_loading: dict[str, tuple[asyncio.Task, float]] = {}
_recent_loads_fast: deque = deque(maxlen=RECENT_LOADS)


def recent_loads_are_fast():
    """At least three in four recent clip loads finished within MISS_WAIT_S, or none has run yet."""
    return sum(_recent_loads_fast) * 4 >= len(_recent_loads_fast) * 3


def listed_version(prefix, object_key):
    manifest = _manifests.get(prefix)
    return manifest.keys.get(object_key) if manifest else None


def encode_clip(audio_format, chunks):
    """One blob: a JSON header of chunk lengths and texts, then the chunks' audio back to back."""
    header = json.dumps({"format": audio_format, "chunks": [[len(audio), text] for audio, text in chunks]}).encode()
    return struct.pack(">I", len(header)) + header + b"".join(audio for audio, _ in chunks)


def decode_clip(blob):
    """(audio_format, [(audio, text_synthesized), ...]) from an encode_clip blob."""
    (header_len,) = struct.unpack(">I", blob[:4])
    header = json.loads(blob[4 : 4 + header_len])
    chunks, offset = [], 4 + header_len
    for length, text in header["chunks"]:
        chunks.append((blob[offset : offset + length], text))
        offset += length
    return header["format"], chunks


class TtsResponseCache:
    """Per-call view of the clips stored for one scope (an organisation) and the play counter behind them."""

    def __init__(self, scope, min_plays, max_age_days, record_play, local=False):
        self.scope = scope
        self.min_plays = min_plays
        self.max_age_s = max_age_days * 86400
        self.record_play = record_play
        self.local = local
        self._store_tasks = set()

    def prefix(self, voice_identity, wire_format):
        return f"{CACHE_ROOT}/{self.scope}/{voice_identity}_{wire_format}/"

    @staticmethod
    def object_key(prefix, text):
        return f"{prefix}{get_md5_hash(text)}{CLIP_SUFFIX}"

    def warm(self, prefix):
        """Start listing the stored clips under prefix unless a fresh list is held or one is loading."""
        manifest = _manifests.setdefault(prefix, Manifest())
        if manifest.loading and not manifest.loading.done():
            return
        if time.time() - manifest.loaded_at < MANIFEST_REFRESH_S:
            return
        manifest.loading = asyncio.create_task(self._load_manifest(prefix, manifest))

    def has(self, object_key, prefix):
        manifest = _manifests.get(prefix)
        return manifest is not None and object_key in manifest.keys

    async def fetch(self, object_key, prefix):
        """A stored reply's (audio_format, chunks), briefly waiting for one not held yet; None means live."""
        blob = recall_clip(object_key)
        if blob is None:
            started = time.perf_counter()
            load, wait_until = self._load(object_key, prefix)
            if not recent_loads_are_fast():
                logger.info(f"Reply clip {object_key} is not in this process yet and loads are slow, synthesizing live")
                return None
            try:
                await asyncio.wait_for(asyncio.shield(load), max(wait_until - started, 0))
            except asyncio.TimeoutError:
                logger.info(
                    f"Reply clip {object_key} did not load within {MISS_WAIT_S * 1000:.0f} ms, synthesizing live"
                )
                return None
            blob = recall_clip(object_key)
            if blob is None:
                return None
            logger.info(f"Waited {(time.perf_counter() - started) * 1000:.0f} ms for reply clip {object_key}")
        try:
            clip = decode_clip(blob)
        except Exception as e:
            logger.error(f"Unreadable reply clip {object_key}, synthesizing live: {e}")
            return None
        return clip if clip[1] else None

    def _load(self, object_key, prefix):
        """(task, wait_until) loading object_key into clip memory, shared by every reply waiting for it."""
        entry = _loading.get(object_key)
        if entry is None:
            load = asyncio.create_task(self._load_clip(object_key, prefix))
            load.add_done_callback(lambda _: _loading.pop(object_key, None))
            entry = _loading[object_key] = (load, time.perf_counter() + MISS_WAIT_S)
        return entry

    async def _load_clip(self, object_key, prefix):
        version = listed_version(prefix, object_key)
        started = time.perf_counter()
        read = asyncio.ensure_future(self._read(object_key))
        # Judged at MISS_WAIT_S, so a read that stalls counts as slow before it ends.
        finished_in_time, _ = await asyncio.wait({read}, timeout=MISS_WAIT_S)
        _recent_loads_fast.append(bool(finished_in_time))
        try:
            blob = await read
            elapsed_s = time.perf_counter() - started
            if not blob or not decode_clip(blob)[1]:
                logger.info(f"Reply clip {object_key} read back empty in {elapsed_s * 1000:.0f} ms")
            elif version is None or listed_version(prefix, object_key) != version:
                # A listing during the read replaced or expired the take that was read.
                logger.info(f"Reply clip {object_key} changed while it loaded, not keeping the take it read")
            else:
                remember_clip(object_key, blob)
                logger.info(f"Loaded reply clip {object_key} in {elapsed_s * 1000:.0f} ms ({len(blob)} bytes)")
        except Exception as e:
            elapsed_s = time.perf_counter() - started
            logger.error(f"Could not load reply clip {object_key} in {elapsed_s * 1000:.0f} ms: {e}")

    def finish_capture(self, capture, audio_seconds, provider_finished=False):
        """Count a completed live play of the line and store its audio once it reaches min_plays.

        provider_finished: the provider itself reported the turn's audio finished, so its alignment text, which can
        drop characters, is not checked against the reply."""
        if not plausible_length(audio_seconds, capture.text):
            logger.info(f"Reply audio {audio_seconds:.2f}s does not fit {len(capture.text)} chars, not counting it")
            return
        # Otherwise providers that align audio to text must have spoken all of it; a dropped socket ends the turn early.
        spoken = "".join("".join(text for _, text in capture.chunks).split())
        if not provider_finished and spoken and spoken != "".join(capture.text.split()):
            logger.info(f"Reply audio covers only part of its text, not counting {capture.object_key}")
            return
        task = asyncio.create_task(self._count_and_store(capture))
        self._store_tasks.add(task)
        task.add_done_callback(self._store_tasks.discard)

    async def _count_and_store(self, capture):
        try:
            plays = await self.record_play(capture.object_key)
            if plays < self.min_plays or self.has(capture.object_key, capture.prefix):
                return
            blob = encode_clip(capture.audio_format, capture.chunks)
            written = await self._write(capture.object_key, blob)
            if written is None:
                logger.info(f"Reply clip {capture.object_key} is being stored by another process, not recording it yet")
                return
            version, stored = written
            _manifests.setdefault(capture.prefix, Manifest()).keys[capture.object_key] = version
            if not stored:
                # Every process plays the take stored first, loading it on its next play of the line.
                forget_clip(capture.object_key)
                logger.info(f"Reply clip {capture.object_key} was stored by another process first, keeping that take")
                return
            remember_clip(capture.object_key, blob)
            logger.info(f"Stored reply clip {capture.object_key} after {plays} plays ({len(blob)} bytes)")
        except Exception as e:
            logger.error(f"Could not count or store reply clip {capture.object_key}: {e}")

    async def _load_manifest(self, prefix, manifest):
        try:
            cutoff = self._cutoff()
            started = time.perf_counter()
            held = dict(manifest.keys)
            listed = await self._list(prefix)
            keys = {key: version for key, modified, version in listed if modified >= cutoff}
            # Takes this process stored while the listing was in flight are newer than the listing.
            stored = {key: version for key, version in manifest.keys.items() if held.get(key) != version}
            for key in (held.keys() | keys.keys()) - stored.keys():
                # A held take that was replaced or expired is dropped, so the next play loads the stored one.
                if held.get(key) != keys.get(key):
                    forget_clip(key)
            manifest.keys = keys | stored
            elapsed_ms = (time.perf_counter() - started) * 1000
            logger.info(
                f"Loaded {len(manifest.keys)} of {len(listed)} reply clips under {prefix} in {elapsed_ms:.0f} ms"
            )
        except Exception as e:
            logger.error(f"Could not list reply clips under {prefix}: {e}")
        finally:
            # A failed listing also waits out the refresh interval rather than retrying on every reply.
            manifest.loaded_at = time.time()

    async def _list(self, prefix):
        if not self.local:
            return await list_s3_objects(BUCKET_NAME, prefix)
        directory = os.path.join(PREPROCESS_DIR, prefix)
        if not os.path.isdir(directory):
            return []
        listed = []
        for entry in os.scandir(directory):
            modified = entry.stat().st_mtime
            listed.append((f"{prefix}{entry.name}", modified, modified))
        return listed

    def _cutoff(self):
        """Clips stored before this epoch second are past max age and get relearned."""
        return time.time() - self.max_age_s

    async def _write(self, object_key, blob):
        """Store blob unless a take of the line within max age is already stored. Returns (version, stored) of the take
        every process plays, stored meaning it is this blob, or None while another process's write is still landing."""
        if self.local:
            path = os.path.join(PREPROCESS_DIR, object_key)
            if os.path.isfile(path) and os.path.getmtime(path) >= self._cutoff():
                return os.path.getmtime(path), False
            if not await store_file(file_key=object_key, file_data=blob, content_type="clip", local=True):
                raise OSError(f"could not write {path}")
            return os.path.getmtime(path), True
        etag = await put_s3_file_if(BUCKET_NAME, object_key, blob, IfNoneMatch="*")
        if etag is None:
            return None
        if etag:
            return etag, True
        modified, etag = await s3_file_version(BUCKET_NAME, object_key)
        if modified >= self._cutoff():
            return etag, False
        # Replaces the expired take only while it is still the one stored; a lost race is settled by the next listing.
        replaced = await put_s3_file_if(BUCKET_NAME, object_key, blob, IfMatch=etag)
        return (replaced, True) if replaced else None

    async def _read(self, object_key):
        if not self.local:
            return await get_s3_file(BUCKET_NAME, object_key)
        path = os.path.join(PREPROCESS_DIR, object_key)
        if not os.path.isfile(path):
            return None
        with open(path, "rb") as f:
            return f.read()
