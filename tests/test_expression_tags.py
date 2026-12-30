"""Expressive tags: how a reply's neutral tags are read, checked against a voice, and removed."""

import re

from bolna.helpers import expression_tags as tags


def test_remove_tags_leaves_only_the_words():
    text = "<<apologetic>> Sorry for the wait. [[pause 400]] Your ID is <<spell: BK4821>>, ^^today^^ [[laugh]] only."
    assert tags.remove_tags(text) == "Sorry for the wait. Your ID is BK4821, today only."


VOICE = tags.Capabilities(
    pause_ms=(100, 3000),
    deliveries=frozenset({"slow", "spell"}),
    moods=frozenset({"warm", "apologetic"}),
    sounds=frozenset({"laugh"}),
)


def test_a_voice_keeps_only_the_tags_it_supports():
    text = "<<apologetic>> Sorry. <<thrilled>> [[pause 400]] Code <<spell: BK4821>>, ^^now^^ [[sigh]] [[laugh]]"
    assert tags.segments(text, VOICE) == [
        tags.Mood("apologetic"),
        tags.Words(" Sorry. "),
        tags.Words(" "),
        tags.Pause(400),
        tags.Words(" Code "),
        tags.Words("BK4821", "spell"),
        tags.Words(", "),
        tags.Words("now"),  # stress isn't supported by this voice: the words stay, plain
        tags.Words(" "),
        tags.Words(" "),
        tags.Sound("laugh"),
    ]


def test_a_voice_without_tag_support_gets_words_only():
    text = "<<warm>> Hi [[pause]] there [[laugh]]"
    assert tags.words_only(tags.segments(text, tags.NO_TAGS)) == " Hi there "


def test_pauses_are_clamped_and_never_back_to_back():
    text = "A [[pause 50]] B [[pause 9000]] C [[pause]] [[pause 700]] D"
    assert [s for s in tags.segments(text, VOICE) if isinstance(s, tags.Pause)] == [
        tags.Pause(100),
        tags.Pause(3000),
        tags.Pause(500),  # the [[pause 700]] right after it is dropped
    ]


def test_a_reply_gets_at_most_the_pauses_left_for_it():
    text = "A [[pause]] B [[pause]] C [[pause]] D"
    kept = tags.segments(text, VOICE, pauses_left=2)
    assert sum(isinstance(s, tags.Pause) for s in kept) == 2
    assert tags.words_only(kept) == "A B C D"


def test_mood_is_kept_only_in_the_voices_mood_languages():
    english_mood = tags.Capabilities(moods=frozenset({"warm"}), mood_languages=frozenset({"en"}))
    assert tags.segments("<<warm>> Hi", english_mood, language="en") == [tags.Mood("warm"), tags.Words(" Hi")]
    assert tags.segments("<<warm>> नमस्ते", english_mood, language="hi") == [tags.Words(" नमस्ते")]


def test_spell_is_kept_only_for_ids_and_emails():
    assert tags.segments("<<spell: support@bolna.ai>>", VOICE) == [tags.Words("support@bolna.ai", "spell")]
    assert tags.segments("<<spell: your order>>", VOICE) == [tags.Words("your order")]


def test_raw_provider_tags_are_removed_unless_the_voice_performs_them():
    text = 'Hi <break time="1s"/> there [calm] ok, <5 minutes [1]'
    assert tags.words_only(tags.segments(text, tags.NO_TAGS)) == "Hi there ok, <5 minutes [1]"
    breaks_only = tags.Capabilities(raw_xml=frozenset({"break"}))
    assert tags.RawTag('<break time="1s"/>', "break") in tags.segments(text, breaks_only)
    brackets = tags.Capabilities(raw_brackets=True)
    assert tags.RawTag("[calm]") in tags.segments(text, brackets)


def test_a_tag_a_piece_ends_inside_is_held_back():
    assert tags.split_unfinished("Sorry for the wait. [[pause") == ("Sorry for the wait. ", "[[pause")
    assert tags.split_unfinished("Code <<spell: BK") == ("Code ", "<<spell: BK")
    assert tags.split_unfinished('Hi <break time="1') == ("Hi ", '<break time="1')
    assert tags.split_unfinished("say ^^now") == ("say ", "^^now")
    assert tags.split_unfinished("Done [[pause 400]] <<warm>> ok") == ("Done [[pause 400]] <<warm>> ok", "")
    assert tags.split_unfinished("if a < b then [1]") == ("if a < b then [1]", "")


def test_a_tag_that_never_closes_loses_its_head_but_keeps_its_words():
    assert tags.split_unfinished("Thanks. [[pause 400", final=True) == ("Thanks. ", "")
    assert tags.split_unfinished("<<warm Sorry for the wait.", final=True) == (" Sorry for the wait.", "")
    assert tags.split_unfinished("Hi ^^now", final=True) == ("Hi now", "")
    assert tags.split_unfinished('Hi <break time="1', final=True) == ("Hi ", "")
    too_long = "<<slow: " + "word " * 20
    assert tags.split_unfinished(too_long) == (" " + "word " * 20, "")


def test_releasing_one_open_tag_still_catches_the_next():
    assert tags.split_unfinished("<<warm Sorry [[pause", final=True) == (" Sorry ", "")


CARTESIA_MODELS = (
    "sonic-3",
    "sonic-3.5",
    "sonic-3.6",
    "sonic-3-2026-01-12",
    "sonic-3.5-2026-05-04",
    "sonic-3.6-2026-08-27",
)
ELEVEN_V3_V4 = ("eleven_v3", "eleven_v3_conversational", "eleven_v4", "eleven_v4_turbo")


def test_current_models_get_every_tag_their_provider_documents():
    for model in CARTESIA_MODELS:
        sonic = tags.capabilities_for("cartesia", model)
        assert sonic.pause_ms == (100, 3000) and {"slow", "fast", "loud", "soft", "spell"} <= sonic.deliveries
        assert {"break", "speed", "volume", "emotion", "spell"} <= sonic.raw_xml and sonic.phonemes
        assert tags.CARTESIA_EMOTIONS <= sonic.moods and sonic.sounds == {"laugh"} and sonic.drops_brackets
        assert sonic.mood_languages is None, model  # every language, whatever the provider's docs say
    assert len(tags.CARTESIA_EMOTIONS) == 58
    for model in ("eleven_flash_v2_5", "eleven_multilingual_v2"):
        ssml = tags.capabilities_for("elevenlabs", model)
        assert ssml.raw_xml == {"break"} and not ssml.drops_brackets and not ssml.moods and not ssml.raw_brackets
    assert tags.capabilities_for("elevenlabs", "eleven_flash_v2").raw_xml == {"break", "phoneme"}
    for model in ELEVEN_V3_V4:
        audio = tags.capabilities_for("elevenlabs", model)
        assert audio.raw_brackets and audio.open_tags, model
        assert {"slow", "fast", "loud", "soft", "stress", "spell"} <= audio.deliveries, model
        assert audio.moods == {"warm", "calm", "apologetic", "sympathetic", "excited"}, model  # the guide's tones


def test_deprecated_sunset_and_unknown_models_get_words_only():
    for provider, model in (
        ("elevenlabs", "eleven_turbo_v2_5"),
        ("elevenlabs", "eleven_turbo_v2"),
        ("elevenlabs", "eleven_multilingual_v1"),
        ("cartesia", "sonic-2"),
        ("cartesia", "sonic-turbo"),
        ("cartesia", "sonic-3-2025-10-27"),
        ("cartesia", "sonic-english"),
        ("cartesia", "sonic-preview"),
        ("cartesia", "sonic-latest"),
        ("cartesia", "sonic-4"),
        ("sarvam", "bulbul:v3"),
    ):
        assert tags.capabilities_for(provider, model) == tags.NO_TAGS, model


def test_cartesia_tones_become_its_emotion_tag_in_every_language():
    sonic = tags.capabilities_for("cartesia", "sonic-3.6")
    for language in ("en", "hi", "ta"):
        kept = tags.segments("<<excited>> Great! <<warm>> Hi <<thrilled>> ok", sonic, language=language)
        assert tags.format_cartesia(kept) == '<emotion value="excited"/> Great! <emotion value="content"/> Hi ok'


def test_cartesia_keeps_its_own_emotion_volume_and_pronunciation_tags():
    text = (
        'Hi <emotion value="sad"/> sorry <volume ratio="1.5"/> loud <volume ratio="1.0"/> '
        "Welcome to <<k|ɑ|ɹ|ˈ|t|i|ʒ|ə>> support."
    )
    for model in ("sonic-3", "sonic-3.5", "sonic-3.6"):
        assert tags.format_cartesia(tags.segments(text, tags.capabilities_for("cartesia", model))) == text, model
    # Elsewhere a pronunciation has no words to fall back to, and a voice never reads its symbols aloud.
    assert tags.words_only(tags.segments(text, tags.NO_TAGS)) == "Hi sorry loud Welcome to support."


def test_loud_and_soft_spans_in_each_voices_own_syntax():
    reply = "<<loud: Hello>> and <<soft: thanks>>."
    sonic = tags.segments(reply, tags.capabilities_for("cartesia", "sonic-3.6"))
    assert tags.format_cartesia(sonic, volume=1.2) == (
        ' <volume ratio="1.8"/> Hello <volume ratio="1.2"/> and <volume ratio="0.72"/> thanks <volume ratio="1.2"/> .'
    )
    assert '<volume ratio="2.0"/>' in tags.format_cartesia(sonic, volume=1.9)  # inside Cartesia's 0.5-2.0
    v4 = tags.segments(reply, tags.capabilities_for("elevenlabs", "eleven_v4"))
    assert tags.format_audio_tags(v4) == " [loudly] Hello and [softly] thanks ."
    flash = tags.segments(reply, tags.capabilities_for("elevenlabs", "eleven_flash_v2_5"))
    assert tags.format_eleven_ssml(flash) == "Hello and thanks."


def test_elevenlabs_v3_and_v4_take_any_tone_sound_and_delivery():
    for model in ELEVEN_V3_V4:
        kept = tags.segments(
            "<<thrilled>> Wow [[gasps]] ok <<fast: one two>> [[sigh]] fine", tags.capabilities_for("elevenlabs", model)
        )
        assert tags.format_audio_tags(kept) == "[thrilled] Wow [gasps] ok [quickly] one two [sighs] fine", model


def test_every_documented_elevenlabs_audio_tag_reaches_v3_and_v4_as_written():
    text = (
        "[laughs] [whispers] [sighs] [sarcastic] [curious] [excited] [crying] [gunshot] [applause] [clapping] "
        "[explosion] [swallows] [gulps] [strong French accent] [sings] [woo] [short pause] [long pause] Hi… I'm SO happy "
        "[speaking softly in a strong British accent while smiling] ok"
    )
    for model in ELEVEN_V3_V4:
        assert tags.format_audio_tags(tags.segments(text, tags.capabilities_for("elevenlabs", model))) == text, model


def test_phoneme_is_kept_on_flash_v2_and_elsewhere_its_word_is_spoken():
    text = 'Say <phoneme alphabet="ipa" ph="təˈmɑːtoʊ">tomato</phoneme> now.'
    flash_v2 = tags.segments(text, tags.capabilities_for("elevenlabs", "eleven_flash_v2"))
    assert tags.format_eleven_ssml(flash_v2) == text
    for model in ("eleven_flash_v2_5", "eleven_multilingual_v2"):
        assert tags.format_eleven_ssml(tags.segments(text, tags.capabilities_for("elevenlabs", model))) == (
            "Say tomato now."
        )
    assert tags.format_audio_tags(tags.segments(text, tags.capabilities_for("elevenlabs", "eleven_v4"))) == (
        "Say tomato now."
    )


def test_elevenlabs_v2_models_drop_bracketed_tags_but_say_bracketed_words():
    for model in ("eleven_flash_v2_5", "eleven_multilingual_v2"):
        ssml = tags.capabilities_for("elevenlabs", model)
        assert (
            tags.words_only(tags.segments("[gunshot] Hi [Gold] there [laughs] [2nd floor]", ssml))
            == " Hi Gold there [2nd floor]"
        ), model
        # As the voice says it with the setting off.
        plans = tags.segments("Pick the [Gold] plan or [Silver] plan.", ssml)
        assert tags.format_eleven_ssml(plans) == "Pick the Gold plan or Silver plan.", model


def test_a_span_written_with_single_brackets_keeps_its_words():
    sonic = tags.capabilities_for("cartesia", "sonic-3.6")
    for text in ("pincode <slow: चार पाँच शून्य> है?", "pincode <slow:चार पाँच शून्य> है?"):
        kept = tags.segments(text, sonic)
        assert tags.Words("चार पाँच शून्य", "slow") in kept, text
        assert tags.words_only(tags.segments(text, tags.NO_TAGS)) == "pincode चार पाँच शून्य है?"
    assert tags.split_unfinished("pincode <slow: चार") == ("pincode ", "<slow: चार")


def test_the_transcript_drops_bracketed_tags_when_the_voice_treats_brackets_as_tags():
    text = "[gunshot] Pick [Gold] now [speaking softly in a strong British accent while smiling] ok."
    assert tags.remove_tags(text, brackets=True) == "Pick now ok."
    assert tags.remove_tags("Press [1] now", brackets=True) == "Press [1] now"  # not a tag: no letter first


def test_every_tag_spelling_is_handled_never_left_as_text():
    text = "A [[pause 0.5s]] B [[pause 400ms]] C <<soft tone>> D [[clears throat]] E <<tone: calm>> F"
    assert tags.words_only(tags.segments(text, tags.NO_TAGS)) == "A B C D E calm F"
    assert [s for s in tags.segments(text, VOICE) if isinstance(s, tags.Pause)] == [tags.Pause(500), tags.Pause(400)]


def test_stray_angle_or_square_brackets_never_cost_the_reply_its_words():
    assert tags.split_unfinished("Call us if x<y then press one.", final=True) == ("Call us if x<y then press one.", "")
    assert tags.split_unfinished("Press [Enter to continue now", final=True) == ("Press Enter to continue now", "")
    assert tags.split_unfinished('Hi <break time="1', final=True) == ("Hi ", "")


def test_a_flood_of_openers_neither_crashes_nor_loses_words():
    assert tags.split_unfinished("<<" * 3000, final=True) == ("", "")
    assert tags.split_unfinished("[a" * 3000, final=True) == ("a" * 3000, "")


def test_a_tag_that_never_closes_keeps_its_numbers():
    assert tags.remove_tags("Your PIN is <<spell: 4821") == "Your PIN is 4821"
    assert tags.remove_tags("Read <<slow: 98 76 54") == "Read 98 76 54"
    assert tags.split_unfinished("Ok [[pause 1.5s", final=True) == ("Ok ", "")


def test_a_malformed_tag_or_a_bracketed_word_keeps_its_words():
    assert tags.words_only(tags.segments("ID <<spell BK4821>> ok.", tags.NO_TAGS)) == "ID BK4821 ok."
    assert tags.words_only(tags.segments("Read <<slow 98 76 54>>.", tags.NO_TAGS)) == "Read 98 76 54."
    assert tags.words_only(tags.segments("Choose [Gold] or [Silver].", tags.NO_TAGS)) == "Choose Gold or Silver."
    assert tags.RawTag("[Gold]") in tags.segments("Choose [Gold].", tags.Capabilities(raw_brackets=True))


def test_a_bracketed_tag_word_is_removed_but_other_bracketed_words_are_kept():
    text = "[warmly] Hello [laughs] ok [Gold] [short pause] fine [French accent] hi [Silver]."
    assert tags.words_only(tags.segments(text, tags.NO_TAGS)) == " Hello ok Gold fine hi Silver."


def test_delivery_directions_agents_write_are_tags_however_they_are_combined():
    text = (
        "[smiling] Hi [warm and friendly] there [warm, cheerful, fast] ok [gently reassuring] [calm and steady] "
        "[lightly curious] [casual, rapid] [energetic] [starts laughing] [strong Hindi accent] done"
    )
    assert tags.words_only(tags.segments(text, tags.NO_TAGS)) == " Hi there ok done"


def test_the_providers_documented_tags_are_tag_words():
    documented = (
        "laughs harder, wheezing, whispers, sighs, exhales, sarcastic, mischievously, applause, clears throat, "
        "inhales deeply, annoyed, appalled, deadpan, sheepishly, content, serene, melancholic, skeptical, determined, "
        "gunshot, explosion"
    )
    assert all(tags.is_expressive_word(word) for word in documented.split(", "))


def test_placeholders_and_real_text_in_brackets_keep_their_words():
    text = "Hi [name], your [plan name] for the [water purifier] is ready, [sir]. [call ended]"
    assert tags.words_only(tags.segments(text, tags.NO_TAGS)) == text.replace("[", "").replace("]", "")


def test_cartesia_drops_every_bracket_it_does_not_perform_as_the_voice_itself_would():
    sonic = tags.capabilities_for("cartesia", "sonic-3.6")
    kept = tags.segments("[warm and friendly] Pick [Gold] now [laughter]", sonic)
    assert tags.words_only(kept) == " Pick now "
    assert tags.RawTag("[laughter]") in kept


def test_a_raw_break_is_a_pause_on_a_voice_that_pauses_another_way():
    v4 = tags.capabilities_for("elevenlabs", "eleven_v4_turbo")
    assert tags.segments('Hi <break time="1.5s"/> there', v4) == [
        tags.Words("Hi "),
        tags.Pause(1500),
        tags.Words(" there"),
    ]
    assert tags.segments('Hi <break time="300ms" /> there', v4)[1] == tags.Pause(300)


def test_rules_spell_ids_and_slow_phone_numbers_and_otps():
    text = (
        "Booking BK48217 is done. Vehicle number KA01AB1234. Call 9876543210 or +919876543210. Your OTP is 482913. "
        "आपका ओटीपी 4829 है।"
    )
    kept = tags.segments(text, tags.capabilities_for("cartesia", "sonic-3.6"), rules=True)
    marked = {(s.text, s.delivery) for s in kept if isinstance(s, tags.Words) and s.delivery}
    assert marked == {
        ("BK48217", "spell"),
        ("KA01AB1234", "spell"),
        ("9876543210", "slow"),
        ("+919876543210", "slow"),
        ("482913", "slow"),
        ("4829", "slow"),
    }


def test_rules_leave_amounts_years_units_and_product_names_alone():
    text = (
        "In 2024 we sold 15000 units: 100MB, 2BHK, 4K, iPhone15, COVID19, 24X7 and Rs 1,25,000. Pin code 560001 ok. "
        "Use code SAVE10, GET50, WELCOME20 or FESTIVE100 at checkout."  # promo codes are said as words, not letters
    )
    kept = tags.segments(text, tags.capabilities_for("cartesia", "sonic-3.6"), rules=True)
    assert [s for s in kept if isinstance(s, tags.Words) and s.delivery] == [tags.Words("560001", "slow")]


def test_rules_leave_text_inside_a_tag_as_written():
    kept = tags.segments(
        "<<fast: BK48217>> and <<slow: 98765 43210>> ok", tags.capabilities_for("cartesia", "sonic-3.6"), rules=True
    )
    assert kept[0] == tags.Words("BK48217", "fast") and kept[2] == tags.Words("98765 43210", "slow")


REPLY = "<<apologetic>> Sorry. [[pause 400]] Your ID <<spell: BK4821>> is <<slow: 98765 43210>> ok ^^now^^ [[laugh]]"


def _format(provider, model, fn, **kw):
    return fn(tags.segments(REPLY, tags.capabilities_for(provider, model)), **kw)


def test_cartesia_gets_its_own_ssml_with_speed_back_to_the_agents_speed():
    assert _format("cartesia", "sonic-3.6", tags.format_cartesia, speed=1.25) == (
        '<emotion value="apologetic"/> Sorry. <break time="400ms"/> Your ID <spell>BK4821</spell> is <speed ratio="1.0"/> 98765 43210 '
        '<speed ratio="1.25"/> ok now [laughter] '
    )


def test_elevenlabs_v2_gets_ssml_breaks_and_spelled_out_codes():
    assert _format("elevenlabs", "eleven_flash_v2_5", tags.format_eleven_ssml) == (
        ' Sorry. <break time="0.4s" /> Your ID B K 4 8 2 1 is 98765 43210 ok now '
    )


def test_elevenlabs_v3_and_v4_get_audio_tags():
    assert _format("elevenlabs", "eleven_v4_turbo", tags.format_audio_tags) == (
        "[apologetic] Sorry. [short pause] Your ID B K 4 8 2 1 is [slowly] 98765 43210 ok NOW [laughs] "
    )
    long_pause = tags.segments("A [[pause 1500]] B <<warm>> C", tags.capabilities_for("elevenlabs", "eleven_v4_turbo"))
    assert tags.format_audio_tags(long_pause) == "A [long pause] B [warmly] C"


def test_a_slow_or_fast_span_stays_inside_cartesias_speed_range():
    sonic = tags.capabilities_for("cartesia", "sonic-3.6")
    slow = tags.format_cartesia(tags.segments("<<slow: 1 2 3>>", sonic), speed=0.7)
    fast = tags.format_cartesia(tags.segments("<<fast: 1 2 3>>", sonic), speed=1.4)
    assert '<speed ratio="0.6"/>' in slow and '<speed ratio="1.5"/>' in fast


def test_the_prompt_guide_offers_only_what_the_voice_performs():
    v4 = tags.prompt_guide(tags.capabilities_for("elevenlabs", "eleven_v4_turbo"))
    assert "[[pause" in v4 and "<<slow:" in v4 and "<<warm>>" in v4 and "[[laugh]]" in v4
    flash = tags.prompt_guide(tags.capabilities_for("elevenlabs", "eleven_flash_v2_5"))
    assert "[[pause" in flash and "<<warm>>" not in flash and "[[laugh]]" not in flash and "<<slow:" not in flash
    sonic = tags.prompt_guide(tags.capabilities_for("cartesia", "sonic-3.6"))
    assert "<<apologetic>>" in sonic and "<<warm>>" in sonic and "[[laugh]]" in sonic
    assert tags.prompt_guide(tags.NO_TAGS) == ""


def test_every_voice_gets_an_example_with_only_the_tags_it_performs():
    for provider, model in (
        ("cartesia", "sonic-3"),
        ("cartesia", "sonic-3.6"),
        ("elevenlabs", "eleven_flash_v2_5"),
        ("elevenlabs", "eleven_flash_v2"),
        ("elevenlabs", "eleven_v3"),
        ("elevenlabs", "eleven_v3_conversational"),
        ("elevenlabs", "eleven_v4"),
        ("elevenlabs", "eleven_v4_turbo"),
    ):
        caps = tags.capabilities_for(provider, model)
        guide = tags.prompt_guide(caps)
        assert "\nExample: " in guide, model
        for s in tags.parse(guide):
            if isinstance(s, tags.Pause):
                assert caps.pause_ms, model
            elif isinstance(s, tags.Mood):
                assert caps.open_tags or s.name in caps.moods, (model, s)
            elif isinstance(s, tags.Sound):
                assert caps.open_tags or s.name in caps.sounds, (model, s)
            elif isinstance(s, tags.Words) and s.delivery:
                assert s.delivery in caps.deliveries, (model, s)


def test_the_prompt_guide_says_which_moment_each_mood_is_for():
    v4 = tags.capabilities_for("elevenlabs", "eleven_v4_turbo")
    guide = tags.prompt_guide(v4)
    for mood in v4.moods:
        assert re.search(rf"<<{mood}>> [a-z]", guide), mood


def test_the_guide_leaves_codes_to_the_spelling_rule():
    # The rules spell a code out but skip anything already inside a tag, so a code the LLM slows is never spelled.
    for provider, model in (("cartesia", "sonic-3.6"), ("elevenlabs", "eleven_v3_conversational")):
        guide = tags.prompt_guide(tags.capabilities_for(provider, model))
        slow_line = next(line for line in guide.splitlines() if "<<slow: …>>" in line)
        assert "code" not in slow_line.split("<<slow: …>>")[0], model
        assert "is spelled out automatically" in slow_line and "<<spell: …>>" in slow_line, model
        assert not re.search(r"<<slow:\s*[A-Z0-9 -]+>>", guide), model  # no example slows a code either
    assert tags.segments("Your reference is BK48217.", tags.capabilities_for("cartesia", "sonic-3.6"), rules=True)[
        1
    ] == tags.Words("BK48217", "spell")


def test_a_code_the_llm_slows_is_still_spelled():
    reply = "Ref <<slow: BK48217>>, promo <<slow: DIWALI10>>, helpline <<slow: 9876543210>>, fare <<slow: ₹1,250>>."
    spans = tags.segments(reply, tags.capabilities_for("cartesia", "sonic-3.6"), rules=True)
    assert {s.text: s.delivery for s in spans if isinstance(s, tags.Words) and s.delivery} == {
        "BK48217": "spell",
        "DIWALI10": "slow",  # a promo word is said, not spelled
        "9876543210": "slow",
        "₹1,250": "slow",
    }


def test_the_transcript_keeps_bracketed_text_that_is_not_a_tag_and_no_gap_where_a_tag_was():
    assert tags.remove_tags("Pick [Gold] now [smiling]. Thanks [warm and friendly]!") == "Pick Gold now. Thanks!"


def test_crafted_text_cannot_stall_the_parser():
    import time

    crafted = [
        "<<a" + " " * 300 + ":" + "\n" * 600 + "<>>",
        "<<a:" + " " * 9990 + "<>>",
        "<<a" + " " * 5000 + "x" * 4000,
        "[[pause 5" + " " * 9000 + "x",
        "[[laugh" + " " * 9000 + "]",
        "<<warm>> Hello" + "\n" * 40000 + "there",  # a long run of line breaks, no punctuation after it
        "[[pause 1]] Hi" + " \n" * 20000 + "x",
        "[[" + " " * 40000,
        "<<k|" + "ɑ|" * 20000,  # a pronunciation that never closes
        "Hi <slow:" + " x" * 20000,  # a single-bracket span that never closes
        "[a" + "b" * 20000 + "]",  # a bracket far longer than any tag
    ]
    for text in crafted:
        started = time.perf_counter()
        tags.remove_tags(text)
        tags.remove_tags(text, brackets=True)
        tags.has_tags(text)
        assert time.perf_counter() - started < 0.5, text[:12]


def test_a_huge_pause_value_is_clamped_not_a_crash():
    assert tags.parse("[[pause " + "9" * 400 + "]]") == [tags.Pause(60000)]
    huge_break = '<break time="' + "9" * 400 + 's"/>'
    v4 = tags.capabilities_for("elevenlabs", "eleven_v4_turbo")
    assert tags.segments(f"Hi {huge_break} there", v4)[1] == tags.Pause(3000)
    assert tags.remove_tags("Hi [[pause " + "9" * 400 + "]] there") == "Hi there"


def test_a_tag_an_interruption_cut_off_is_removed_from_the_saved_text():
    assert tags.remove_tags("Your OTP is <<slow: 4 7") == "Your OTP is 4 7"
    assert tags.remove_tags("Sure [[pause") == "Sure"
    assert tags.remove_tags("It is ^^really") == "It is really"


def test_text_without_tags_is_saved_exactly_as_written():
    for text in ("हो गया है ।", "Odds are 3 : 1 ", "Press [1] now"):
        assert tags.remove_tags(text) == text


def test_a_spell_the_reply_already_wrote_is_not_wrapped_again():
    sonic = tags.capabilities_for("cartesia", "sonic-3.6")
    sent = tags.format_cartesia(tags.segments("Your ID is <spell>BK48217</spell>.", sonic, rules=True))
    assert sent.count("<spell>") == 1 and sent.count("</spell>") == 1


def test_a_sound_at_the_very_end_of_a_reply_is_dropped_on_elevenlabs_v3_and_v4():
    v4 = tags.capabilities_for("elevenlabs", "eleven_v4_turbo")
    last = tags.segments("<<warm>> Done. [[pause 400]] See you Monday. [[laugh]] ", v4, end_of_reply=True)
    assert not any(isinstance(s, tags.Sound) for s in last)
    raw = tags.segments("[warmly] Done. [long pause] See you. [laughs] [sighs]", v4, end_of_reply=True)
    assert tags.format_audio_tags(raw) == "[warmly] Done. [long pause] See you. "
    # Only at the very end of the reply: a laugh mid-reply, or in a piece that isn't the last, stays.
    assert tags.Sound("laugh") in tags.segments("Ha! [[laugh]] That was fun.", v4, end_of_reply=True)
    assert tags.Sound("laugh") in tags.segments("See you. [[laugh]]", v4, end_of_reply=False)
    # Cartesia plays a trailing laugh fine, so it keeps it.
    sonic = tags.capabilities_for("cartesia", "sonic-3.6")
    assert tags.Sound("laugh") in tags.segments("See you. [[laugh]]", sonic, end_of_reply=True)


def test_the_guide_lets_the_customers_own_prompt_ask_for_other_tags():
    guide = tags.prompt_guide(tags.capabilities_for("elevenlabs", "eleven_v4_turbo"))
    assert "Never write any other tag" not in guide
    assert "unless your instructions ask for them" in guide


def test_a_single_bracket_span_that_never_closes_keeps_its_words():
    assert tags.split_unfinished("pincode <slow: चार पाँच", final=True) == ("pincode  चार पाँच", "")


def test_a_bracketed_name_with_a_number_keeps_its_words():
    assert tags.remove_tags("Use code [Happy 2025] today. Plan [Calm 2.0] is live.") == (
        "Use code Happy 2025 today. Plan Calm 2.0 is live."
    )
    assert tags.remove_tags("[warmly] Hi [short pause] there.") == "Hi there."


def test_a_voice_text_log_row_has_the_same_columns_as_a_text_to_speech_row():
    from datetime import datetime

    from bolna.enums import LogComponent
    from bolna.helpers.utils import _request_log_row

    def row(component):
        message = {
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f"),
            "component": component,
            "direction": "request",
            "leg_id": "-",
            "sequence_id": 1,
            "model": "elevenlabs",
            "data": "[calm] Hi.",
            "cached": False,
            "engine": "eleven_v4_turbo",
            "latency": None,
        }
        return _request_log_row(message)

    voice, tts = row(LogComponent.VOICE_TEXT), row(LogComponent.SYNTHESIZER)
    assert len(voice) == len(tts) and voice[6] == "[calm] Hi." and voice[-2] == "eleven_v4_turbo"
    assert LogComponent.VOICE_TEXT.display_name == "Text-to-speech, as sent to the voice"


def test_the_guide_offers_more_expression_where_the_voice_has_it():
    v4 = tags.prompt_guide(tags.capabilities_for("elevenlabs", "eleven_v4_turbo"))
    for offer in ("<<curious>>", "<<loud: …>>", "<<soft: …>>", "<<whispers>>", "[[sigh]]", "[[gasps]]"):
        assert offer in v4, offer
    for request in ("Only if the caller asks", "accent", "<<sings>>", "[[applause]]", "<<crying>>"):
        assert request not in v4, request  # a caller can't talk a business agent into singing or crying
    # An agent whose own prompt asks for one still gets it: the tag reaches the voice.
    v4_caps = tags.capabilities_for("elevenlabs", "eleven_v4_turbo")
    assert tags.format_audio_tags(tags.segments("<<sings>> Happy birthday!", v4_caps)) == "[sings] Happy birthday!"
    sonic = tags.prompt_guide(tags.capabilities_for("cartesia", "sonic-3.6"))
    assert "<<happy>>" in sonic and "<<loud: …>>" in sonic
    assert "<<whispers>>" not in sonic and "[[sigh]]" not in sonic and "accent" not in sonic
    flash = tags.prompt_guide(tags.capabilities_for("elevenlabs", "eleven_flash_v2_5"))
    assert "<<loud" not in flash and "<<curious>>" not in flash and "<<whispers>>" not in flash


def test_the_guide_keeps_tones_for_their_moments():
    guide = tags.prompt_guide(tags.capabilities_for("elevenlabs", "eleven_v4_turbo"))
    assert "most replies need none" in guide


def test_a_written_break_gets_the_same_limits_as_a_pause():
    text = 'Hi [[pause 400]] <break time="1s"/> there <break time="45s"/> ok'
    sonic = tags.capabilities_for("cartesia", "sonic-3.6")
    assert (
        tags.format_cartesia(tags.segments(text, sonic)) == 'Hi <break time="400ms"/> there <break time="3000ms"/> ok'
    )
    flash = tags.segments(text, tags.capabilities_for("elevenlabs", "eleven_flash_v2_5"))
    assert tags.format_eleven_ssml(flash) == 'Hi <break time="0.4s" /> there <break time="3.0s" /> ok'
    many = " ".join(f'step {i} <break time="1s"/>' for i in range(6))
    assert sum(isinstance(s, tags.Pause) for s in tags.segments(many, sonic)) == tags.MAX_PAUSES_PER_REPLY


def test_codes_are_spelled_only_after_a_word_that_names_them():
    sonic = tags.capabilities_for("cartesia", "sonic-3.6")

    def spelled(text):
        kept = tags.segments(text, sonic, rules=True)
        return [s.text for s in kept if isinstance(s, tags.Words) and s.delivery == "spell"]

    for code in ("NH-48", "A320-200", "ISO-9001", "HTTP-404", "FY2025-26", "RTX4090"):
        assert spelled(f"Take {code} to get there.") == [], code
    assert spelled("Your PAN is ABCDE1234F.") == ["ABCDE1234F"]
    assert spelled("Your booking reference is BK48217.") == ["BK48217"]
    assert spelled("आपका बुकिंग आईडी BK48217 है।") == ["BK48217"]
    assert spelled("Use code NEWYEAR2026 or SAVE10 today.") == []  # a word and a number is said, not spelled


def test_the_words_before_a_code_can_come_from_the_previous_piece():
    sonic = tags.capabilities_for("cartesia", "sonic-3.6")
    kept = tags.segments("BK48217, please note it.", sonic, rules=True, before="Your booking reference is")
    assert kept[0] == tags.Words("BK48217", "spell")
    assert tags.segments("482913.", sonic, rules=True, before="Your OTP is")[0] == tags.Words("482913", "slow")
    assert tags.last_words("is BK48217, please note it.", "Your booking reference") == "please note it."


def test_a_capitalised_bracket_is_a_name_and_keeps_its_words():
    text = "Try [Calm] app, a [Trust] fund, the [Patient] portal or [Bright Smile] dental."
    assert tags.remove_tags(text) == "Try Calm app, a Trust fund, the Patient portal or Bright Smile dental."
    assert tags.remove_tags("[calm] Hi [British accent] there.") == "Hi there."  # tags and accents still go


def test_has_tags_sees_a_tag_that_never_closes():
    assert tags.has_tags("Hello [[pause") and tags.has_tags("Thanks <<warm")
    assert not tags.has_tags("Hello there, press [1] now.")
