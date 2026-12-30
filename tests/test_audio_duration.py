"""Converting a buffer size to seconds, which is what timing decisions rest on.

Telephony mulaw carries one byte per sample where PCM carries two, so getting the encoding wrong
misjudges when the agent has finished speaking.
"""

import pytest

from bolna.helpers.utils import calculate_audio_duration, mp3_duration_s

# One MPEG-1 Layer III frame at 128 kbps, 44.1 kHz, no padding: a 4-byte header, then 413 bytes of payload.
MP3_FRAME_128K = b"\xff\xfb\x90\x00" + b"\x00" * 413
# One MPEG-2 Layer III frame at 64 kbps, 22.05 kHz: 72 * 64000 // 22050 = 208 bytes.
MP3_FRAME_64K_MPEG2 = b"\xff\xf3\x80\x00" + b"\x00" * 204
# The same frame at 32 kbps: 72 * 32000 // 22050 = 104 bytes.
MP3_FRAME_32K_MPEG2 = b"\xff\xf3\x40\x00" + b"\x00" * 100


def _xing_frame(frames, header=MP3_FRAME_64K_MPEG2[:4], side_info=17, flags=0x1, frame_bytes=208):
    """An encoder's Xing/Info header frame: the clip's own frame count in the first frame it writes.

    The tag sits after the frame's side information (17 bytes for MPEG-2 stereo), and the frame is padded out to
    the length its header declares."""
    tag = b"Info" + flags.to_bytes(4, "big") + frames.to_bytes(4, "big") + b"\x00" * 96
    body = b"\x00" * side_info + tag
    return header + body + b"\x00" * (frame_bytes - 4 - len(body))


def test_pcm_duration_counts_two_bytes_per_sample():
    assert calculate_audio_duration(32000, 16000) == 1.0


def test_mulaw_duration_counts_one_byte_per_sample():
    """Halving this would have the agent think it finished speaking twice as fast."""
    assert calculate_audio_duration(8000, 8000, format="mulaw") == 1.0


def test_both_mulaw_spellings_agree():
    assert calculate_audio_duration(8000, 8000, format="ulaw") == calculate_audio_duration(8000, 8000, format="mulaw")


def test_channels_and_bit_depth_are_honoured():
    assert calculate_audio_duration(32000, 8000, channels=2) == 1.0
    assert calculate_audio_duration(8000, 8000, bit_depth=8) == 1.0


@pytest.mark.parametrize(
    "frame, bitrate", [(MP3_FRAME_128K, 128_000), (MP3_FRAME_64K_MPEG2, 64_000)], ids=["mpeg1", "mpeg2"]
)
def test_an_mp3_lasts_its_size_over_its_bitrate(frame, bitrate):
    clip = frame * 100
    assert mp3_duration_s(clip) == pytest.approx(len(clip) * 8 / bitrate)


def test_an_id3_tag_before_the_first_frame_is_not_counted():
    tag = b"ID3\x04\x00\x00\x00\x00\x00\x14" + b"\x00" * 20  # a 20-byte tag body
    clip = MP3_FRAME_128K * 50
    assert mp3_duration_s(tag + clip) == pytest.approx(len(clip) * 8 / 128_000)


def test_a_sync_pattern_inside_the_audio_is_not_taken_for_a_frame():
    # Bytes that look like a 32 kbps header, followed by a real frame 3 bytes later instead of a frame length later.
    clip = b"\xff\xfb\x10\x00" + b"\x00" * 3 + MP3_FRAME_128K * 50
    assert mp3_duration_s(clip) == pytest.approx(len(MP3_FRAME_128K) * 50 * 8 / 128_000)


@pytest.mark.parametrize("data", [b"", b"\x7f" * 16000, b"RIFF" + b"\x00" * 100], ids=["empty", "mulaw", "wav"])
def test_audio_with_no_mp3_frame_has_no_mp3_length(data):
    assert mp3_duration_s(data) is None


def test_a_xing_header_frame_states_the_whole_clip_length():
    """LAME writes its header at 64 kbps ahead of 32 kbps audio, so the header frame's own bitrate reports a quarter
    of the clip. Its frame count is the length that counts."""
    clip = _xing_frame(100) + MP3_FRAME_32K_MPEG2 * 99
    assert mp3_duration_s(clip) == pytest.approx(100 * 576 / 22050)


def test_a_variable_bitrate_clip_lasts_its_declared_frames():
    clip = _xing_frame(50) + MP3_FRAME_32K_MPEG2 * 25 + MP3_FRAME_64K_MPEG2 * 24
    assert mp3_duration_s(clip) == pytest.approx(50 * 576 / 22050)


def test_a_xing_tag_without_a_frame_count_falls_back_to_the_bitrate():
    clip = _xing_frame(0, flags=0x2) + MP3_FRAME_64K_MPEG2 * 99
    assert mp3_duration_s(clip) == pytest.approx(len(clip) * 8 / 64_000)


def test_the_xing_tag_is_found_after_a_mono_frame_s_side_information():
    mono_128k = b"\xff\xfb\x90\xc0"  # MPEG-1, 128 kbps, 44.1 kHz, mono: 17 bytes of side information
    clip = _xing_frame(100, header=mono_128k, frame_bytes=417) + MP3_FRAME_128K * 99
    assert mp3_duration_s(clip) == pytest.approx(100 * 1152 / 44100)
