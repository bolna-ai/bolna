"""A whole LLM reply is learned from its live audio and replayed once the line has played often enough."""

import asyncio
import time
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from botocore.exceptions import ClientError

from bolna.agent_manager.task_manager import TaskManager
from bolna.helpers import tts_clips, utils
from bolna.helpers import tts_response_cache as cache_module
from bolna.helpers.tts_response_cache import Capture, TtsResponseCache, decode_clip, encode_clip

TEXT = "Sure, which day suits you for the test drive?"
CHUNKS = [(b"\x7f" * 8000, "Sure, which day"), (b"\x7e" * 16000, " suits you for the test drive?")]


def _forget():
    cache_module._manifests.clear()
    cache_module._loading.clear()
    tts_clips._clips.clear()
    tts_clips._clip_bytes = 0


@pytest.fixture(autouse=True)
def fresh_pod_state():
    _forget()
    yield
    _forget()


def _cache(plays=20, min_plays=20):
    return TtsResponseCache(
        scope="org-1", min_plays=min_plays, max_age_days=30, record_play=AsyncMock(return_value=plays)
    )


def test_clip_round_trips_its_chunks_and_format():
    assert decode_clip(encode_clip("mulaw", CHUNKS)) == ("mulaw", CHUNKS)


def _s3(*put_results, modified=None):
    """An S3 client whose put_object answers in turn: None stores, an error code string raises that ClientError."""

    async def put(**kwargs):
        result = put_results[min(put.count, len(put_results) - 1)]
        put.count += 1
        if result is not None:
            raise ClientError({"Error": {"Code": result}}, "PutObject")
        return {"ETag": f'"take{put.count}"'}

    put.count = 0
    client = SimpleNamespace(put_object=AsyncMock(side_effect=put))
    stored_at = modified if modified is not None else time.time()
    client.head_object = AsyncMock(
        return_value={"LastModified": datetime.fromtimestamp(stored_at, timezone.utc), "ETag": '"abc"'}
    )
    return client


async def _store(cache, client, chunks=CHUNKS):
    prefix = cache.prefix("voice", "mulaw")
    key = cache.object_key(prefix, TEXT)
    with patch.object(utils, "s3_client", AsyncMock(return_value=client)):
        await cache._count_and_store(Capture(key, prefix, TEXT, list(chunks), "mulaw"))
    return prefix, key


@pytest.mark.asyncio
async def test_line_is_stored_once_it_reaches_min_plays():
    client = _s3(None)
    prefix, key = await _store(_cache(plays=19), client)
    client.put_object.assert_not_awaited()
    assert not _cache().has(key, prefix)

    at = _cache(plays=20)
    await _store(at, client)
    client.put_object.assert_awaited_once()
    assert client.put_object.await_args.kwargs["Key"] == key
    assert client.put_object.await_args.kwargs["IfNoneMatch"] == "*", "only the first take of a line is stored"
    assert at.has(key, prefix)
    assert cache_module._manifests[prefix].keys[key] == '"take1"'
    assert at.fetch(key) == ("mulaw", CHUNKS)

    await _store(_cache(plays=21), client)
    client.put_object.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_line_another_process_stored_first_keeps_that_take():
    cache = _cache(plays=20)
    prefix, key = await _store(cache, _s3("PreconditionFailed"))
    assert cache_module._manifests[prefix].keys[key] == '"abc"'
    assert tts_clips.recall_clip(key) is None, "its own take would play alongside the stored one"


@pytest.mark.asyncio
async def test_a_line_still_being_stored_by_another_process_is_left_to_it():
    cache = _cache(plays=20)
    prefix, key = await _store(cache, _s3("ConditionalRequestConflict"))
    assert not cache.has(key, prefix), "the next listing or play settles which take landed"
    assert tts_clips.recall_clip(key) is None


@pytest.mark.asyncio
async def test_an_expired_take_is_replaced_only_while_it_is_still_stored():
    expired = time.time() - 31 * 86400
    client = _s3("PreconditionFailed", None, modified=expired)
    cache = _cache(plays=20)
    key = cache.object_key(cache.prefix("voice", "mulaw"), TEXT)
    tts_clips.remember_clip(key, encode_clip("mulaw", CHUNKS[:1]))
    prefix, key = await _store(cache, client)
    assert client.put_object.await_args.kwargs["IfMatch"] == '"abc"'
    assert cache.fetch(key) == ("mulaw", CHUNKS), "the process that relearned the line plays its new take"

    _forget()
    beaten = _s3("PreconditionFailed", "PreconditionFailed", modified=expired)
    cache = _cache(plays=20)
    prefix, key = await _store(cache, beaten)
    assert beaten.put_object.await_count == 2
    assert tts_clips.recall_clip(key) is None, "another process replaced it first"
    assert not cache.has(key, prefix), "the next listing records the take that replaced it"


@pytest.mark.asyncio
async def test_listing_drops_held_takes_that_were_replaced_or_expired():
    cache = _cache()
    prefix = cache.prefix("voice", "mulaw")
    kept, replaced, expired, overwritten = (
        f"{prefix}{name}.clip" for name in ("kept", "replaced", "expired", "overwritten")
    )
    now, day_ago = time.time(), time.time() - 86400
    held = {kept: '"a"', replaced: '"b"', expired: '"c"', overwritten: '"d"'}
    cache_module._manifests[prefix] = cache_module.Manifest(keys=dict(held))
    for key in held:
        tts_clips.remember_clip(key, encode_clip("mulaw", CHUNKS))
    listing = [
        (kept, day_ago, '"a"', 100),
        (replaced, now, '"b2"', 100),
        (expired, now - 31 * 86400, '"c"', 100),
        # Written by a process that stores without a condition, right after this one stored its own take.
        (overwritten, day_ago, '"d2"', 100),
    ]
    cache._read = AsyncMock(return_value=None)
    with patch.object(cache_module, "list_s3_objects", AsyncMock(return_value=listing)):
        await cache._load_manifest(prefix, cache_module._manifests[prefix])
        await cache_module._manifests[prefix].preloading

    assert tts_clips.recall_clip(kept) is not None
    assert tts_clips.recall_clip(replaced) is None, "another process relearned the line"
    assert tts_clips.recall_clip(overwritten) is None
    assert tts_clips.recall_clip(expired) is None
    assert cache.has(replaced, prefix) and cache.has(overwritten, prefix) and not cache.has(expired, prefix)


@pytest.mark.asyncio
async def test_failed_store_is_not_recorded_and_a_later_play_retries():
    cache = _cache(plays=20)
    prefix, key = await _store(cache, _s3("AccessDenied"))
    assert not cache.has(key, prefix)
    assert tts_clips.recall_clip(key) is None

    cache.record_play.return_value = 21
    client = _s3(None)
    await _store(cache, client)
    client.put_object.assert_awaited_once()
    assert cache.has(key, prefix)


@pytest.mark.asyncio
async def test_truncated_capture_is_not_counted():
    cache = _cache()
    prefix = cache.prefix("voice", "mulaw")
    cache.finish_capture(Capture(cache.object_key(prefix, TEXT), prefix, TEXT, list(CHUNKS), "mulaw"), 0.2)
    await asyncio.sleep(0)
    cache.record_play.assert_not_awaited()


@pytest.mark.asyncio
async def test_capture_cut_short_of_its_text_is_not_counted():
    cache = _cache()
    prefix = cache.prefix("voice", "mulaw")
    cut = [CHUNKS[0], (CHUNKS[1][0], " suits you")]
    cache.finish_capture(Capture(cache.object_key(prefix, TEXT), prefix, TEXT, cut, "mulaw"), 3.0)
    await asyncio.sleep(0)
    cache.record_play.assert_not_awaited()


@pytest.mark.asyncio
async def test_lossy_alignment_counts_when_the_provider_reports_the_turn_finished():
    """ElevenLabs v4 alignment drops commas and parts of Devanagari clusters from audio that is complete."""
    cache = _cache(plays=1)
    prefix = cache.prefix("voice", "mulaw")
    lossy = [CHUNKS[0], (CHUNKS[1][0], " suits you for the test drive")]
    cache.finish_capture(Capture(cache.object_key(prefix, TEXT), prefix, TEXT, lossy, "mulaw"), 3.0, True)
    await asyncio.sleep(0)
    cache.record_play.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_reported_finish_still_needs_a_plausible_length():
    cache = _cache(plays=1)
    prefix = cache.prefix("voice", "mulaw")
    cache.finish_capture(Capture(cache.object_key(prefix, TEXT), prefix, TEXT, list(CHUNKS), "mulaw"), 0.2, True)
    await asyncio.sleep(0)
    cache.record_play.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("blob", [b"\x00\x00\x01\x00garbage", encode_clip("mulaw", [])])
async def test_unreadable_clip_reads_as_missing(blob):
    cache = _cache()
    tts_clips.remember_clip("key", blob)
    assert cache.fetch("key") is None


@pytest.mark.asyncio
async def test_a_clip_this_process_lacks_goes_live_and_loads_for_later():
    cache = _cache()
    cache._read = AsyncMock(return_value=encode_clip("mulaw", CHUNKS))

    assert cache.fetch("key") is None
    await asyncio.gather(*list(cache_module._background))

    assert cache.fetch("key") == ("mulaw", CHUNKS)
    cache._read.assert_awaited_once_with("key")


@pytest.mark.asyncio
async def test_a_take_stored_while_the_listing_is_in_flight_is_kept():
    cache = _cache()
    prefix = cache.prefix("voice", "mulaw")
    manifest = cache_module._manifests[prefix] = cache_module.Manifest(keys={})
    key = f"{prefix}new.clip"

    async def listing_that_misses_the_write(bucket, listed_prefix):
        manifest.keys[key] = '"a"'
        tts_clips.remember_clip(key, encode_clip("mulaw", CHUNKS))
        return []

    with patch.object(cache_module, "list_s3_objects", listing_that_misses_the_write):
        await cache._load_manifest(prefix, manifest)

    assert manifest.keys == {key: '"a"'}
    assert tts_clips.recall_clip(key) is not None


@pytest.mark.asyncio
async def test_manifest_drops_clips_older_than_max_age():
    cache = _cache()
    prefix = cache.prefix("voice", "mulaw")
    fresh, stale = f"{prefix}fresh.clip", f"{prefix}stale.clip"
    listing = [(fresh, time.time() - 86400, '"a"', 100), (stale, time.time() - 31 * 86400, '"b"', 100)]
    cache._read = AsyncMock(return_value=None)
    with patch.object(cache_module, "list_s3_objects", AsyncMock(return_value=listing)):
        cache.warm(prefix)
        await cache_module._manifests[prefix].loading
        await cache_module._manifests[prefix].preloading
    assert cache.has(fresh, prefix)
    assert not cache.has(stale, prefix)


@pytest.mark.asyncio
async def test_failed_listing_waits_out_the_refresh_interval():
    cache = _cache()
    prefix = cache.prefix("voice", "mulaw")
    listing = AsyncMock(side_effect=OSError("denied"))
    with patch.object(cache_module, "list_s3_objects", listing):
        cache.warm(prefix)
        await cache_module._manifests[prefix].loading
        cache.warm(prefix)
        await cache_module._manifests[prefix].loading
    listing.assert_awaited_once()


@pytest.mark.asyncio
async def test_listing_preloads_its_clips_newest_first_into_free_memory_only():
    cache = _cache()
    prefix = cache.prefix("voice", "mulaw")
    blob = encode_clip("mulaw", CHUNKS)
    newest, middle, oldest = (f"{prefix}{name}.clip" for name in ("newest", "middle", "oldest"))
    now = time.time()
    listing = [
        (oldest, now - 3 * 86400, '"c"', len(blob)),
        (newest, now - 86400, '"a"', len(blob)),
        (middle, now - 2 * 86400, '"b"', len(blob)),
    ]
    cache._read = AsyncMock(return_value=blob)
    with (
        patch.object(tts_clips, "CLIP_MEMORY_BYTES", 3 * len(blob)),
        patch.object(cache_module, "list_s3_objects", AsyncMock(return_value=listing)),
    ):
        tts_clips.remember_clip("played", blob)
        cache.warm(prefix)
        await cache_module._manifests[prefix].loading
        await cache_module._manifests[prefix].preloading

    assert [call.args[0] for call in cache._read.await_args_list] == [newest, middle]
    assert tts_clips.holds_clip(newest) and tts_clips.holds_clip(middle) and not tts_clips.holds_clip(oldest)
    assert tts_clips.holds_clip("played")


def test_a_preloaded_clip_is_evicted_before_any_played_clip():
    blob = encode_clip("mulaw", CHUNKS)
    with patch.object(tts_clips, "CLIP_MEMORY_BYTES", 2 * len(blob)):
        tts_clips.remember_clip("played", blob)
        assert tts_clips.keep_clip_if_room("preloaded", blob)
        assert not tts_clips.keep_clip_if_room("no-room", blob)
        tts_clips.remember_clip("played-next", blob)

    assert tts_clips.holds_clip("played") and tts_clips.holds_clip("played-next")
    assert not tts_clips.holds_clip("preloaded")


@pytest.mark.asyncio
async def test_a_failed_read_stops_the_preload_until_the_next_listing():
    cache = _cache()
    prefix = cache.prefix("voice", "mulaw")
    listing = [(f"{prefix}{n}.clip", time.time() - n, f'"{n}"', 100) for n in range(3)]
    cache._read = AsyncMock(side_effect=OSError("throttled"))
    with patch.object(cache_module, "list_s3_objects", AsyncMock(return_value=listing)):
        cache.warm(prefix)
        await cache_module._manifests[prefix].loading
        await cache_module._manifests[prefix].preloading

    cache._read.assert_awaited_once()
    assert not cache_module._loading


@pytest.mark.asyncio
async def test_a_clip_that_expires_while_it_is_preloaded_is_not_held():
    cache = _cache()
    prefix = cache.prefix("voice", "mulaw")
    key = f"{prefix}expiring.clip"
    manifest = cache_module._manifests[prefix] = cache_module.Manifest(keys={key: '"a"'})

    async def read_while_a_listing_expires_it(object_key):
        manifest.keys.pop(object_key)
        return encode_clip("mulaw", CHUNKS)

    cache._read = read_while_a_listing_expires_it
    await cache._preload_clips(prefix, manifest, [(key, 100)])

    assert not tts_clips.holds_clip(key)


def _tm(cache):
    tm = TaskManager.__new__(TaskManager)
    tm.tts_response_cache = cache
    tm._response_captures = {}
    tm._synth_pushed_sequences = set()
    tm._replayed_reply_keys = set()
    tm.synthesizer_cached_characters = 0
    tm.turn_based_conversation = False
    tm.is_web_based_call = False
    tm.sampling_rate = 8000
    tm.synthesizer_provider = "elevenlabs"
    tm.run_id = "run"
    tm.fixed_line_voices = {None: "voice"}
    synth = MagicMock(spec=["get_engine", "_upsert_turn_latency"])
    tm.tools = {"output": SimpleNamespace(get_provider=lambda: "plivo"), "synthesizer": synth}
    tm._TaskManager__enqueue_synthesized = MagicMock()
    return tm


def _reply_meta(sequence_id=3, **extra):
    return {"sequence_id": sequence_id, "turn_id": 2, "end_of_llm_stream": True, **extra}


def _stored(cache):
    prefix = cache.prefix("voice", "mulaw")
    key = cache.object_key(prefix, TEXT)
    cache_module._manifests[prefix] = cache_module.Manifest(keys={key: '"stored"'}, loaded_at=time.time())
    tts_clips.remember_clip(key, encode_clip("mulaw", CHUNKS))
    return key


@pytest.mark.asyncio
async def test_stored_reply_replays_its_chunks_then_ends_the_turn():
    cache = _cache()
    _stored(cache)
    tm = _tm(cache)
    with patch("bolna.agent_manager.task_manager.convert_to_request_log"):
        assert await tm._TaskManager__replay_cached_reply(TEXT, _reply_meta())
    sent = [c.args[0] for c in tm._TaskManager__enqueue_synthesized.call_args_list]
    assert [m["data"] for m in sent] == [audio for audio, _ in CHUNKS] + [b"\x00"]
    assert [m["meta_info"].get("text_synthesized") for m in sent] == [text for _, text in CHUNKS] + [""]
    assert [m["meta_info"].get("is_first_chunk") for m in sent[:2]] == [True, False]
    assert sent[-1]["meta_info"]["end_of_synthesizer_stream"] is True
    assert tm.synthesizer_cached_characters == len(TEXT)


@pytest.mark.asyncio
async def test_unreadable_stored_reply_goes_live():
    cache = _cache()
    key = _stored(cache)
    tts_clips._clips[key] = b"\x00\x00\x01\x00garbage"
    tm = _tm(cache)
    assert not await tm._TaskManager__replay_cached_reply(TEXT, _reply_meta())
    tm._TaskManager__enqueue_synthesized.assert_not_called()
    assert tm.synthesizer_cached_characters == 0


@pytest.mark.asyncio
async def test_same_line_twice_in_a_call_goes_live_the_second_time():
    cache = _cache()
    _stored(cache)
    tm = _tm(cache)
    with patch("bolna.agent_manager.task_manager.convert_to_request_log"):
        assert await tm._TaskManager__replay_cached_reply(TEXT, _reply_meta(sequence_id=3))
        assert not await tm._TaskManager__replay_cached_reply(TEXT, _reply_meta(sequence_id=5))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "meta",
    [
        _reply_meta(end_of_llm_stream=False),
        _reply_meta(sequence_id=-1),
        _reply_meta(message_category="agent_hangup"),
    ],
)
async def test_only_a_whole_llm_reply_is_looked_up(meta):
    cache = _cache()
    _stored(cache)
    tm = _tm(cache)
    assert not await tm._TaskManager__replay_cached_reply(TEXT, meta)
    assert not tm._response_captures


@pytest.mark.asyncio
async def test_a_later_push_of_a_started_reply_is_not_looked_up():
    cache = _cache()
    _stored(cache)
    tm = _tm(cache)
    assert not await tm._TaskManager__replay_cached_reply("Sure,", _reply_meta(end_of_llm_stream=False))
    assert not await tm._TaskManager__replay_cached_reply(TEXT, _reply_meta())


@pytest.mark.asyncio
async def test_unstored_reply_is_captured_and_handed_over_at_its_end():
    cache = _cache()
    cache.finish_capture = MagicMock()
    tm = _tm(cache)
    assert not await tm._TaskManager__replay_cached_reply(TEXT, _reply_meta())
    for index, (audio, text) in enumerate(CHUNKS):
        tm._TaskManager__capture_reply_audio(
            {"data": audio, "meta_info": {"sequence_id": 3, "format": "mulaw", "text_synthesized": text}}, index == 0
        )
    tm._TaskManager__capture_reply_audio(
        {"data": b"\x00", "meta_info": {"sequence_id": 3, "end_of_synthesizer_stream": True}}, False
    )
    capture, seconds, provider_finished = cache.finish_capture.call_args.args
    assert capture.chunks == CHUNKS and capture.audio_format == "mulaw" and capture.wire_format == "mulaw"
    assert seconds == pytest.approx(3.0)
    assert provider_finished is False
    assert not tm._response_captures


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "finished_for,opened_its_turn,provider_finished",
    [(3, True, True), (2, True, False), (None, True, False), (3, False, False)],
)
async def test_only_the_reply_s_own_reported_finish_reaches_the_cache(finished_for, opened_its_turn, provider_finished):
    """An earlier turn's end can arrive under this reply's sequence, and this reply's opening can arrive under the
    earlier reply's sequence when that reply left text entries unanswered; neither finish vouches for this audio."""
    cache = _cache()
    cache.finish_capture = MagicMock()
    tm = _tm(cache)
    assert not await tm._TaskManager__replay_cached_reply(TEXT, _reply_meta())
    tm._TaskManager__capture_reply_audio(
        {"data": CHUNKS[0][0], "meta_info": {"sequence_id": 3, "format": "mulaw"}}, opened_its_turn
    )
    tm._TaskManager__capture_reply_audio(
        {
            "data": b"\x00",
            "meta_info": {"sequence_id": 3, "end_of_synthesizer_stream": True, "turn_audio_complete_for": finished_for},
        },
        False,
    )
    assert cache.finish_capture.call_args.args[2] is provider_finished
