"""The expressive_tags setting: off by default, and only honoured where tags are supported."""

from bolna.models import Synthesizer

CARTESIA = {"voice": "Neha", "voice_id": "v1", "model": "sonic-3.6", "language": "en"}
SARVAM = {"voice": "Pooja", "voice_id": "pooja", "model": "bulbul:v3", "language": "hi"}


def test_expressive_tags_is_off_by_default():
    assert Synthesizer(provider="cartesia", provider_config=CARTESIA).expressive_tags is False


def test_expressive_tags_is_kept_for_cartesia_and_forced_off_for_other_providers():
    assert Synthesizer(provider="cartesia", provider_config=CARTESIA, expressive_tags=True).expressive_tags is True
    assert Synthesizer(provider="sarvam", provider_config=SARVAM, expressive_tags=True).expressive_tags is False


def test_expressive_tags_stays_off_when_the_llm_cut_is_too_small_to_keep_a_tag_whole():
    for size, kept in ((1, False), (19, False), (20, True), (40, True)):
        synth = Synthesizer(provider="cartesia", provider_config=CARTESIA, expressive_tags=True, buffer_size=size)
        assert synth.expressive_tags is kept


def test_expressive_tags_stays_off_on_deprecated_and_unknown_models():
    eleven = {"voice": "Viraj", "voice_id": "v2"}
    for model, kept in (("eleven_flash_v2_5", True), ("eleven_v4_turbo", True), ("eleven_turbo_v2_5", False)):
        synth = Synthesizer(provider="elevenlabs", provider_config={**eleven, "model": model}, expressive_tags=True)
        assert synth.expressive_tags is kept, model
    sonic_2 = {**CARTESIA, "model": "sonic-2"}
    assert Synthesizer(provider="cartesia", provider_config=sonic_2, expressive_tags=True).expressive_tags is False
