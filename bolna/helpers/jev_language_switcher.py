"""Jev (TypeSafe System One) as the language-switch judge.

Jev answers narrow typed questions about the caller's turn, and `decide_from_answers` applies the rules
of LANGUAGE_SWITCH_SYSTEM_PROMPT to those answers in code (`decide_explicit_from_answers` does the same for
EXPLICIT_LANGUAGE_SWITCH_SYSTEM_PROMPT). The result has the same fields as LanguageSwitcher.decide(), so the
gates and the switch path downstream are unchanged.
"""

import asyncio
import copy
import os
import string
import time
import unicodedata
from dataclasses import dataclass

import aiohttp

from bolna.helpers.language_switcher import (
    DEFAULT_LANGUAGE_SWITCH_LLM,
    RUNTIME_FALLBACK_AFTER,
    LanguageSwitcher,
    resolve_switch_llm_credentials,
)
from bolna.constants import HAN_CHARACTER_RANGES
from bolna.helpers.logger_config import configure_logger
from bolna.helpers.utils import HAN_CHARACTER, word_tokens
from bolna.llms import LiteLLM

logger = configure_logger(__name__)

JEV_MODEL_PREFIX = "typesafe/"
DEFAULT_JEV_MODEL = "jev-1.13.0"
DEFAULT_JEV_API_BASE = "https://api.typesafe.ai"
DEFAULT_JEV_TIMEOUT_S = 4.0

# Decision thresholds on Jev's 0-1 answers.
REQUEST_MIN = 0.5
# bolna's default LANGUAGE_SWITCH_MIN_CONFIDENCE: an auto-mode request below it would only be gated there.
SWITCH_MIN = 0.7
UNNAMED_REQUEST_MIN = 0.85
REFUSAL_MIN = 0.5
SUBSTANTIVE_MIN = 0.5
DATA_STRONG = 0.75
DRIFT_MIN_SECONDS = 1.0
DRIFT_MIN_TURNS = 1
ENGLISH_FRAME_MIN = 0.55
SELECT_MIN = 0.5
YES_MIN = 0.6
CLEAR_MARGIN = 0.3
# A turn that is only a language's name ("中文", "English.") is as direct a request as Jev scores one.
LANGUAGE_NAME_ALONE_CONFIDENCE = 0.9

LANGS = {
    "en": dict(
        name="English",
        script="latin",
        names="English, इंग्लिश, अंग्रेजी, अंग्रेज़ी, इंग्रजी, ఇంగ్లీష్, இங்கிலீஷ், ಇಂಗ್ಲಿಷ್, ഇംഗ്ലീഷ്, ഇംഗ്ലീഷ, ইংরেজি, "
        "ਅੰਗਰੇਜ਼ੀ, ਇੰਗਲਿਸ਼, ਇੰਗਰੇਜ਼, ଇଂରାଜୀ, અંગ્રેજી, ઇંગ્લિશ",
        telltale="I, you, my, me, want, what, where, please, is, are, was, the, can you, do not",
    ),
    "hi": dict(
        name="Hindi",
        script="devanagari",
        names="Hindi, हिंदी, हिन्दी, హిందీ, ஹிந்தி, ಹಿಂದಿ, ഹിന്ദി, হিন্দি, ਹਿੰਦੀ, હિન્દી, ହିନ୍ଦୀ",
        telltale="main, aap, mujhe, mera, chahiye, nahi, kya, kab, kahan, hai, hoon, tha, raha hai, ka / ki / ke, ko, mein, -iye",
    ),
    "mr": dict(
        name="Marathi",
        script="devanagari",
        names="Marathi, मराठी",
        telltale="mi, tumhi, mala, majha, pahije, nahi, kay, aahe, aahet, hota, -la, -cha / -chi / -che, -aycha",
    ),
    "gu": dict(
        name="Gujarati",
        script="gujarati",
        names="Gujarati, ગુજરાતી, गुजराती",
        telltale="hu, tame, mane, maru, joie, nathi, shu, chhe, chhu, -ma, -vo chhe, kem",
    ),
    "pa": dict(
        name="Punjabi",
        script="gurmukhi",
        names="Punjabi, ਪੰਜਾਬੀ, पंजाबी",
        telltale="main, tusi, mainu, tuhanu, chahida, nahin, haan, si, nu, da / di / de, vich, ji",
    ),
    "bn": dict(
        name="Bengali",
        script="bengali",
        names="Bengali, Bangla, বাংলা, बंगाली, बांग्ला",
        telltale="ami, apni, amar, apnar, lagbe, na, ki, ache, achi, -chi / -chen, -bo / -ben, -eni, korun, bolun",
    ),
    "or": dict(
        name="Odia",
        script="odia",
        names="Odia, Oriya, ଓଡ଼ିଆ, ओड़िया, उड़िया",
        telltale="mu, apana, mote, mora, darkar, nahin, kana, achhi, achhanti, -antu, -ibi, -ku, -re",
    ),
    "kn": dict(
        name="Kannada",
        script="kannada",
        names="Kannada, ಕನ್ನಡ, कन्नड़, కన్నడ, கன்னட",
        telltale="naanu, neevu, nanage, nanna, nimma, beku, illa, enu, -ide, -alli, -ge, maadi",
    ),
    "ta": dict(
        name="Tamil",
        script="tamil",
        names="Tamil, தமிழ், தமிழ, तमिल, తమిళం, తమిళ, ತಮಿಳು, തമിഴ്",
        telltale="naan, neenga, enakku, en, unga, venum, illa, enna, -ren, -reenga, -anum, -unga, irukku",
    ),
    "te": dict(
        name="Telugu",
        script="telugu",
        names="Telugu, తెలుగు, தெலுங்கு, तेलुगु, ತೆಲುಗು",
        telltale="nenu, meeru, naaku, naa, mee, kavali, ledu, emi, -andi, -undi, -aru, -lo",
    ),
    "ml": dict(
        name="Malayalam",
        script="malayalam",
        names="Malayalam, മലയാളം, മലയാള, मलयालम, మలయాళం, மலையாளம்",
        telltale="njan, ningal, enikku, ente, venam, illa, entha, -unnu, -aanu, -um, -il, undu",
    ),
}
SIBLINGS = {
    "hi": "mr, pa, gu",
    "mr": "hi",
    "pa": "hi",
    "gu": "hi",
    "bn": "or, hi",
    "or": "bn",
    "kn": "te",
    "te": "kn, ta",
    "ta": "ml, te",
    "ml": "ta, te",
    "en": "romanized Indian languages",
}
SCRIPT_BLOCKS = [
    ("devanagari", 0x0900, 0x097F),
    ("bengali", 0x0980, 0x09FF),
    ("gurmukhi", 0x0A00, 0x0A7F),
    ("gujarati", 0x0A80, 0x0AFF),
    ("odia", 0x0B00, 0x0B7F),
    ("tamil", 0x0B80, 0x0BFF),
    ("telugu", 0x0C00, 0x0C7F),
    ("kannada", 0x0C80, 0x0CFF),
    ("malayalam", 0x0D00, 0x0D7F),
    ("latin", 0x0041, 0x024F),
    *(("han", low, high) for low, high in HAN_CHARACTER_RANGES),
]
# Devanagari and Latin are shared by several languages, so they map to none.
SCRIPT_TO_LANG = {
    "bengali": "bn",
    "gujarati": "gu",
    "gurmukhi": "pa",
    "odia": "or",
    "tamil": "ta",
    "telugu": "te",
    "kannada": "kn",
    "malayalam": "ml",
}
NUMBER_WORDS = set("zero oh one two three four five six seven eight nine ten double triple hundred thousand".split())
CHINESE_NUMBER_CHARACTERS = set("零〇一二两三四五六七八九十百千万幺")
WORD_EDGES = string.punctuation + "।॥…—–"
CJK_PUNCTUATION = "，。？！、；：～"

LANGUAGE_QUESTION = {
    "type": "choice",
    "instructions": {
        "question": "Which language forms the grammatical frame of `turn.transcript`?",
        "how_to_decide": [
            "Judge by pronouns, function words and verb endings, not by the script the text is written in.",
            "Borrowed words, fillers (achha, haan, okay, theek hai) and language names inside the sentence do not change its language.",
            "When most of the words and grammar are one language, a single trailing word or a short tail in another script belongs to that same language.",
            "Indian languages typed in Latin letters are still those languages, not English.",
            "English words spelled in Indian letters, with no Indian grammar around them, are English.",
            "A lone yes/no word or greeting belongs to the language it comes from.",
        ],
    },
    "criteria": {
        **{
            code: {
                "language": lang["name"],
                "telltale_words_and_endings": lang["telltale"],
                "not_to_confuse_with": SIBLINGS[code],
            }
            for code, lang in LANGS.items()
        },
        "other": {"what": "A language not listed above, or no language at all: only digits, codes, a name or noise"},
    },
}
HAS_CLAUSE = {
    "type": "noul",
    "instructions": "Does `turn.transcript` contain a clause of its own: an inflected or imperative verb, a question "
    "word, or a pronoun with a verb?",
    "criteria": {
        "true": {
            "what": "At least one real clause",
            "examples": ["where is it", "tell me", "I need help", "kab aayega"],
        },
        "false": {
            "what": "No clause: only a yes/no word, greeting, thanks, a name, a noun, or numbers",
            "examples": ["okay", "hello", "thank you", "ticket", "nine eight seven"],
        },
    },
}
FILLER_ONLY = {
    "type": "noul",
    "instructions": "Is `turn.transcript` only an acknowledgment, a greeting, a courtesy word, or one or two borrowed "
    "words, with nothing else?",
    "criteria": {
        "true": {"what": "Only yes / no / okay / hmm, hello / bye, thanks / sorry, or one or two loose borrowed nouns"},
        "false": {"what": "Says something more: a request, a question, a statement with a verb"},
    },
}
DATA_READOUT = {
    "type": "noul",
    "instructions": "Is `turn.transcript` mainly the caller reading out data: digits, a code, an ID, an OTP, or a "
    "phone, order or account number?",
    "criteria": {
        "true": {
            "what": "Mostly digits, spelled letters or number words, maybe with a short lead-in like 'my number is'"
        },
        "false": {"what": "A sentence where numbers, if any, are a small part"},
    },
}
HINDI_OR_MARATHI = {
    "type": "choice",
    "instructions": {
        "question": "Is `turn.transcript` Hindi or Marathi?",
        "how_to_decide": "Both use Devanagari letters, so look at verb endings and small words, not the letters. "
        "आहे and नाही are Marathi; है and नहीं are Hindi. A reply that is only बोला ('go ahead') is Marathi; Hindi "
        "says बोलिए or बोलो.",
    },
    "criteria": {
        "hi": {
            "language": "Hindi",
            "signs": "है, हैं, हूँ, था, रहा, नहीं, मैं, मुझे, मेरा, आप, क्या, कौन, सकते, बताइए, का / की / के "
            "(hai, hain, hoon, tha, raha, mujhe, mera, kya, nahi before the verb)",
        },
        "mr": {
            "language": "Marathi",
            "signs": "आहे, आहेत, होता, नाही, मी, मला, माझा / माझी, तुम्ही, काय, कोण, होऊ, शकत, द्या, सांगितलं, -ला, "
            "-चा / -ची / -चे, -तंय / -तोय as in बोलतंय (aahe, aahet, nahi at the end, mala, majha, tumhi, kay, -tay, "
            "-aycha)",
        },
    },
}
ENGLISH_FRAME = {
    "type": "noul",
    "instructions": "Are the grammar and most of the words of `turn.transcript` English, whatever letters it is written in?",
    "criteria": {
        "true": {
            "what": "An English sentence, even with a filler like arre, yaar or achha, or spelled in Indian letters",
            "examples": ["arre the app is not opening yaar", "वेयर इज़ माय बिल"],
        },
        "false": {
            "what": "An Indian-language sentence, even if it borrows English nouns",
            "examples": ["मेरा bill कब आएगा", "naa account block ayindi"],
        },
    },
}

# Chat: a customer's typed message, where Indian languages are mostly written in English letters, with short forms.
CHAT_TELLTALE = {
    "hi": "kab, kya, kyu, kaise, kitna, kahan, aayega, milega, chahiye, karo, batao, h (hai), nhi / nai, mera, aapka",
    "mr": "kadhi, kay, ka, kasa, kiti, kuthe, yeil, milel, pahije, kara, sanga, aahe, nahi, majha, tumcha, ajun",
    "gu": "kyare, shu, kem, ketlu, kya, aavshe, malshe, joie, karo, kaho, chhe, nathi, maru, tamaru, haju",
    "pa": "kado, ki, kiven, kinna, kithe, aauga, milega, chahida, karo, dasso, hai, nahin, mera, tuhada, hale",
    "bn": "kobe, ki, keno, kemon, koto, kothay, asbe, pabo, lagbe, korun, bolun, ache, na, amar, apnar, ekhono",
    "or": "kebe, kana, kahinki, kemiti, kete, kouthi, asiba, miliba, darkar, karantu, kuhantu, achhi, mora, apananka",
    "kn": "yavaga, yenu, yaake, hege, eshtu, elli, barutte, sigutte, beku, maadi, heli, ide, illa, nanna, nimma, innu",
    "ta": "eppo, eppadi, enna, yen, evlo, enga, varum, kidaikum, venum, pannunga, sollunga, irukku, illa, unga, innum",
    "te": "eppudu, enti, enduku, ela, entha, ekkada, vastundi, dorukutundi, kavali, cheyyandi, cheppandi, ledu, inka",
    "ml": "eppol, enthu, enthinu, engane, ethra, evide, varum, kittum, venam, cheyyu, parayu, undu, illa, ente, ippozhum",
}
CHAT_LANGUAGE_QUESTION = {
    "type": "choice",
    "instructions": {
        "question": "Which language forms the grammatical frame of `turn.transcript`, a message a customer typed "
        "in a chat?",
        "how_to_decide": [
            "Judge by pronouns, function words and verb endings, not by the letters the message is typed in.",
            (
                "Most customers type Indian languages in English letters: 'mera RC kab aayega' is Hindi, 'en RC eppo "
                "varum' is Tamil, 'naa RC eppudu vastundi' is Telugu, 'majha RC kadhi yeil' is Marathi. These are "
                "those languages, not English."
            ),
            (
                "Typed messages shorten words: kb, nhi, nai, kyu, h for hai, plz, msg, thx. Read them as the words "
                "they stand for."
            ),
            (
                "English nouns and terms (RC, transfer, status, courier, address, payment, account) inside an "
                "Indian-language sentence do not make it English."
            ),
            (
                "When most of the words and grammar are one language, a single word or a short tail in another "
                "language belongs to that same language."
            ),
            "English words spelled in Indian letters, with no Indian grammar around them, are English.",
            "A lone yes/no word, thanks or greeting belongs to the language it comes from.",
        ],
    },
    "criteria": {
        **{
            code: {
                "language": lang["name"],
                "telltale_words_and_endings": (
                    f"{lang['telltale']}; typed in chat: {CHAT_TELLTALE[code]}"
                    if code in CHAT_TELLTALE
                    else lang["telltale"]
                ),
                "not_to_confuse_with": SIBLINGS[code],
            }
            for code, lang in LANGS.items()
        },
        "other": {"what": "A language not listed above, or no language at all: only digits, codes, a name or noise"},
    },
}
CHAT_HINDI_OR_MARATHI = {
    **HINDI_OR_MARATHI,
    "instructions": {
        "question": "Is `turn.transcript` Hindi or Marathi?",
        "how_to_decide": "Both are typed in Devanagari or in English letters, so look at verb endings and small "
        "words, not the letters. aahe, aahet, nahi at the end, mala, majha, kay and -tay are Marathi; hai, hain, "
        "mujhe, mera, kya and nahi before the verb are Hindi.",
    },
}
CHAT_ENGLISH_FRAME = {
    "type": "noul",
    "instructions": "Are the grammar and most of the words of `turn.transcript`, a typed chat message, English, "
    "whatever letters it is written in?",
    "criteria": {
        "true": {
            "what": "An English sentence, even with a filler like arre, yaar or achha, or spelled in Indian letters",
            "examples": ["arre the app is not opening yaar", "my RC is not delivered yet", "वेयर इज़ माय बिल"],
        },
        "false": {
            "what": "An Indian-language sentence typed in any letters, even if it borrows English nouns",
            "examples": [
                "mera RC kab aayega",
                "RC transfer status kya hai",
                "naa account block ayindi",
                "मेरा bill कब आएगा",
            ],
        },
    },
}


def _wants_question(code: str, langs: dict = LANGS) -> dict:
    lang = langs[code]
    return {
        "type": "noul",
        "instructions": {
            "question": f"Does the caller in `turn.transcript` ask to talk in {lang['name']}?",
            "language_name_can_be_written_as": lang["names"],
        },
        "criteria": {
            "true": f"Asks for {lang['name']} (talk / speak / switch to it), even right after saying they don't "
            f"understand the agent; says they prefer {lang['name']} or that it is better or easier for them; says "
            f"they will talk in {lang['name']} now; or says the name {lang['name']} two or more times with nothing else",
            "false": f"Does not ask for {lang['name']}: names it in passing, says they can't speak it, only plans to "
            "use it later, or doesn't name it",
        },
    }


def _refuses_question(code: str, langs: dict = LANGS) -> dict:
    lang = langs[code]
    return {
        "type": "noul",
        "instructions": {
            "question": f"Does the caller in `turn.transcript` name {lang['name']} and say they cannot speak it, "
            "cannot understand it, or do not want it?",
            "language_name_can_be_written_as": lang["names"],
        },
        "criteria": {
            "true": f"Names {lang['name']} and rejects it: doesn't know it, doesn't understand it, or asks not to use it",
            "false": f"Does not name {lang['name']} as a language they reject. A general 'I don't understand' is not "
            f"a refusal of {lang['name']}, and neither is the sentence being written in {lang['name']}. Asking for "
            f"{lang['name']} because they can't follow the agent ('I don't understand, speak {lang['name']}') is a "
            "request, never a refusal",
        },
    }


READ_BOTH = (
    "`turn.transcript` and `turn.live_transcript` are two recognizers' text for the same speech. The live one is "
    "locked to the agent's current language and often gets short replies right when the other garbles them, so a "
    "language name or request in either one counts."
)

SAYS_YES = {
    "type": "noul",
    "instructions": "Is the caller's reply in `turn.transcript` or `turn.live_transcript` a yes or an agreement to "
    "`agent_turn`?",
    "criteria": {
        "true": {"what": "Yes, okay, sure, haan, ji, ho, avunu, aamaa, or any agreement, in any language"},
        "false": {"what": "No, a refusal, a question, or a reply about something else"},
    },
}


@dataclass(frozen=True)
class JevProfile:
    """One language family's table and question wording. An agent is judged with the family all its
    languages belong to, so adding a family never changes what Jev is asked for another one."""

    langs: dict
    siblings: dict
    script_to_lang: dict
    language_question: dict
    has_clause: dict
    filler_only: dict
    data_readout: dict
    english_frame: dict
    says_yes: dict
    # Two-language rules the Mandarin family uses and the Indian family leaves off, so Indian decisions stay as
    # they are: a turn that is only a language's name asks for it, and refusing the active language switches
    # to the agent's other one.
    language_name_alone_is_request: bool = False
    refusing_active_language_switches: bool = False


INDIAN_PROFILE = JevProfile(
    LANGS, SIBLINGS, SCRIPT_TO_LANG, LANGUAGE_QUESTION, HAS_CLAUSE, FILLER_ONLY, DATA_READOUT, ENGLISH_FRAME, SAYS_YES
)

MANDARIN_LANGS = {
    "en": dict(
        name="English",
        script="latin",
        names="English, 英文, 英语, 英語",
        telltale=LANGS["en"]["telltale"],
    ),
    "zh": dict(
        name="Mandarin Chinese",
        script="han",
        names="Chinese, Mandarin, 中文, 普通话, 普通話, 汉语, 漢語, 华语, 華語, 国语, 國語, 中国话, 中國話",
        telltale="我, 你, 他, 是, 的, 了, 吗, 呢, 吧, 不, 没有, 要, 想, 可以, 什么, 怎么, 哪里, 多少",
    ),
}
MANDARIN_SIBLINGS = {
    "en": "Chinese written in pinyin",
    "zh": "Cantonese",
}
MANDARIN_LANGUAGE_QUESTION = {
    "type": "choice",
    "instructions": {
        "question": "Which language forms the grammatical frame of `turn.transcript`?",
        "how_to_decide": [
            (
                "Judge by pronouns, function words, particles (吗, 呢, 吧, 了) and word order, not by the letters "
                "the text is written in."
            ),
            "English words inside a Chinese sentence do not change its language: 我要check一下booking is Chinese.",
            (
                "Chinese names of people, companies or places inside an English sentence do not change its "
                "language: I work at 阿里巴巴 is English."
            ),
            (
                "A Chinese filler or greeting in front of an English sentence does not change its language: 嗯, "
                "I want to pay the bill is English."
            ),
            "Chinese written in Latin letters (pinyin) is still Chinese, not English.",
            (
                "A lone yes/no word or greeting belongs to the language it comes from: 好的, 对, 嗯 and 喂 are "
                "Chinese; okay and yes are English."
            ),
        ],
    },
    "criteria": {
        **{
            code: {
                "language": lang["name"],
                "telltale_words_and_endings": lang["telltale"],
                "not_to_confuse_with": MANDARIN_SIBLINGS[code],
            }
            for code, lang in MANDARIN_LANGS.items()
        },
        "other": {"what": "A language not listed above, or no language at all: only digits, codes, a name or noise"},
    },
}
MANDARIN_HAS_CLAUSE = {
    "type": "noul",
    "instructions": "Does `turn.transcript` contain a clause of its own: a verb, a question word, or a pronoun "
    "with a verb?",
    "criteria": {
        "true": {
            "what": "At least one real clause",
            "examples": ["where is it", "tell me", "多少钱", "我要付款", "什么时候到"],
        },
        "false": {
            "what": "No clause: only a yes/no word, greeting, thanks, a name, a noun, or numbers",
            "examples": ["okay", "hello", "好的", "喂", "谢谢", "一二三"],
        },
    },
}
MANDARIN_FILLER_ONLY = {
    **FILLER_ONLY,
    "criteria": {
        "true": {
            "what": "Only yes / no / okay / hmm, hello / bye, thanks / sorry, in English or Chinese (嗯, 对, 好, "
            "好的, 是的, 哦, 喂, 谢谢, 不好意思), or one or two loose borrowed nouns"
        },
        "false": FILLER_ONLY["criteria"]["false"],
    },
}
MANDARIN_DATA_READOUT = {
    **DATA_READOUT,
    "criteria": {
        "true": {
            "what": "Mostly digits, spelled letters or number words, English or Chinese (一 二 三, 幺 for one), "
            "maybe with a short lead-in like 'my number is' or 我的号码是"
        },
        "false": DATA_READOUT["criteria"]["false"],
    },
}
MANDARIN_ENGLISH_FRAME = {
    **ENGLISH_FRAME,
    "criteria": {
        "true": {
            "what": "An English sentence, even with a Chinese filler like 嗯 or 那个 in front or a Chinese name inside",
            "examples": ["嗯 can you tell me the amount", "那个 my payment failed", "I work at 阿里巴巴"],
        },
        "false": {
            "what": "A Chinese sentence, even if it borrows English words",
            "examples": ["我要check一下我的booking", "这个payment什么时候到"],
        },
    },
}
MANDARIN_SAYS_YES = {
    **SAYS_YES,
    "criteria": {
        "true": {
            "what": "Yes, okay, sure, 好, 好的, 可以, 是, 是的, 对, 行, 没问题, or any agreement, in any language"
        },
        "false": SAYS_YES["criteria"]["false"],
    },
}
MANDARIN_PROFILE = JevProfile(
    MANDARIN_LANGS,
    MANDARIN_SIBLINGS,
    {"han": "zh"},
    MANDARIN_LANGUAGE_QUESTION,
    MANDARIN_HAS_CLAUSE,
    MANDARIN_FILLER_ONLY,
    MANDARIN_DATA_READOUT,
    MANDARIN_ENGLISH_FRAME,
    MANDARIN_SAYS_YES,
    language_name_alone_is_request=True,
    refusing_active_language_switches=True,
)


def _agent_offer_question(codes: list, langs: dict = LANGS) -> dict:
    return {
        "type": "choice",
        "instructions": {
            "question": "Does `agent_turn` ask the caller to choose or confirm the language of the conversation?",
            "how_to_decide": [
                "Judge the meaning of the whole agent turn, in any language or script.",
                "Offering one language, or asking whether to continue in or switch to one language, is that language.",
                "Asking which language the caller prefers, or offering two or more languages, is several.",
                "Anything else, including a turn that is merely spoken in some language, is none.",
            ],
        },
        "criteria": {
            "none": {"what": "No question or offer about which language to use"},
            "several": {"what": "Asks which language to use, or offers two or more languages"},
            **{code: {"what": f"Offers, or asks to confirm, only {langs[code]['name']}"} for code in codes},
        },
    }


def _explicit_wants_question(code: str, langs: dict = LANGS) -> dict:
    lang = langs[code]
    return {
        "type": "noul",
        "instructions": {
            "question": f"Does the caller ask the agent to talk in {lang['name']}, or ask whether it can speak "
            f"{lang['name']}?",
            "how_to_read": READ_BOTH,
            "language_name_can_be_written_as": lang["names"],
        },
        "criteria": {
            "true": f"Asks to talk / speak / reply / switch in {lang['name']} (even right after saying they don't "
            f"understand the agent), asks whether the agent can speak or understand {lang['name']}, says they prefer "
            f"{lang['name']} or that it is better or easier for them, says they will talk in {lang['name']} now, or "
            f"says the name {lang['name']} two or more times with nothing else",
            "false": f"Does not ask for {lang['name']}: names it in passing, quotes someone, says they can't speak "
            "it, only plans to use it later, or doesn't name it",
        },
    }


def _selects_question(code: str, langs: dict = LANGS) -> dict:
    lang = langs[code]
    return {
        "type": "noul",
        "instructions": {
            "question": f"Does the caller's reply choose {lang['name']} in answer to the language question in "
            "`agent_turn`?",
            "how_to_read": READ_BOTH,
            "language_name_can_be_written_as": lang["names"],
        },
        "criteria": {
            "true": f"Answers the agent's language question by choosing {lang['name']}: the name alone is enough, "
            f"or an ordinal ('the second one') that points to {lang['name']} in `agent_turn`",
            "false": f"Does not choose {lang['name']}, picks another language, rejects it, or `agent_turn` asked "
            "no language question",
        },
    }


def _reading_both(question: dict) -> dict:
    return {**question, "instructions": {**question["instructions"], "how_to_read": READ_BOTH}}


def jev_code(label: str) -> str:
    """The LANGS code for an agent label; the backend writes Odia as `od`."""
    base = (label or "").split("-")[0].lower()
    return "or" if base == "od" else base


def profile_for(labels) -> JevProfile | None:
    """The language family all of the agent's labels belong to; None when they span families or one is unknown."""
    codes = {jev_code(label) for label in labels or []}
    if not codes:
        return None
    for profile in (INDIAN_PROFILE, MANDARIN_PROFILE):
        if codes <= set(profile.langs):
            return profile
    return None


def supports_labels(labels) -> bool:
    return profile_for(labels) is not None


def script_of(text: str) -> str:
    counts = {}
    for ch in str(text):
        if ch.isalpha() or unicodedata.category(ch).startswith("M"):
            for name, lo, hi in SCRIPT_BLOCKS:
                if lo <= ord(ch) <= hi:
                    counts[name] = counts.get(name, 0) + 1
    return max(counts, key=counts.get) if counts else ""


def names_language(text: str, code: str, langs: dict = LANGS) -> bool:
    lowered = unicodedata.normalize("NFC", str(text)).lower()
    return any(name.strip().lower() in lowered for name in langs[code]["names"].split(",") if name.strip())


def language_named_alone(text: str, langs: dict) -> str | None:
    """The language whose name is the whole turn ("中文", "English."), or None."""
    bare = unicodedata.normalize("NFC", str(text)).strip(WORD_EDGES + string.whitespace + CJK_PUNCTUATION).lower()
    for code, lang in langs.items():
        if any(bare == name.strip().lower() for name in lang["names"].split(",") if name.strip()):
            return code
    return None


def refuses_language(a: dict, code: str, text: str, langs: dict = LANGS) -> bool:
    # A refusal must also outscore any request for the same language: asking for a language while saying
    # you can't follow the agent scores both, and the request is what the caller means.
    refusal = a.get(f"refuses_{code}", 0)
    request = max(a.get(f"wants_{code}", 0), a.get(f"selects_{code}", 0))
    return refusal >= REFUSAL_MIN and refusal >= request and names_language(text, code, langs)


def data_tokens(text: str) -> tuple[int, int]:
    """(data words, words). Words split on spaces so Indic vowel signs and "don't" stay whole. A digit group
    weighs up to two spoken words: "98765" outweighs one word, while a year like "2027" stays two. Chinese has
    no spaces, so a run with Chinese characters is weighed character by character."""
    hits = total = 0
    for token in str(text).split():
        token = token.strip(WORD_EDGES)
        if not token:
            continue
        for piece in word_tokens(token) if HAN_CHARACTER.search(token) else [token]:
            digits = min(sum(ch.isdigit() for ch in piece), 2)
            if digits:
                hits += digits
                total += digits
                continue
            total += 1
            spelled_letter = len(piece) == 1 and piece.isascii() and piece.isalpha() and piece not in ("I", "a")
            hits += piece.lower() in NUMBER_WORDS or spelled_letter or piece in CHINESE_NUMBER_CHARACTERS
    return hits, total


def default_instructions(family: str = "indian") -> dict:
    """Return the editable production default Jev instructions for a language family ('indian' or 'mandarin')."""
    profile = MANDARIN_PROFILE if family == "mandarin" else INDIAN_PROFILE
    lq = profile.language_question
    out = {
        "family": "mandarin" if profile is MANDARIN_PROFILE else "indian",
        "model": DEFAULT_JEV_MODEL,
        "language_question": lq["instructions"]["question"],
        "language_how_to_decide": list(lq["instructions"]["how_to_decide"]),
        "language_other": lq["criteria"]["other"]["what"],
        "language_telltales": {
            code: crit["telltale_words_and_endings"] for code, crit in lq["criteria"].items() if code != "other"
        },
        "has_clause_instructions": profile.has_clause["instructions"],
        "has_clause_true": profile.has_clause["criteria"]["true"]["what"],
        "has_clause_false": profile.has_clause["criteria"]["false"]["what"],
        "filler_only_instructions": profile.filler_only["instructions"],
        "filler_only_true": profile.filler_only["criteria"]["true"]["what"],
        "filler_only_false": profile.filler_only["criteria"]["false"]["what"],
        "data_readout_instructions": profile.data_readout["instructions"],
        "data_readout_true": profile.data_readout["criteria"]["true"]["what"],
        "data_readout_false": profile.data_readout["criteria"]["false"]["what"],
        "english_frame_instructions": profile.english_frame["instructions"],
        "english_frame_true": profile.english_frame["criteria"]["true"]["what"],
        "english_frame_false": profile.english_frame["criteria"]["false"]["what"],
        "wants_true_extra": "",
        "wants_false_extra": "",
        "refuses_true_extra": "",
        "refuses_false_extra": "",
    }
    if profile is INDIAN_PROFILE:
        out["hindi_or_marathi_how_to_decide"] = HINDI_OR_MARATHI["instructions"]["how_to_decide"]
        out["hindi_or_marathi_hi_signs"] = HINDI_OR_MARATHI["criteria"]["hi"]["signs"]
        out["hindi_or_marathi_mr_signs"] = HINDI_OR_MARATHI["criteria"]["mr"]["signs"]
    return out


def apply_instruction_overrides(payload: dict, instruction_overrides: dict | None) -> dict:
    """Return a deep copy of a Jev request payload with optional instruction overrides applied."""
    if not instruction_overrides:
        return payload
    out = copy.deepcopy(payload)
    qs = out.get("questions") or {}

    if "language" in qs:
        lq = qs["language"]
        if "language_question" in instruction_overrides:
            lq["instructions"]["question"] = instruction_overrides["language_question"]
        if "language_how_to_decide" in instruction_overrides:
            lq["instructions"]["how_to_decide"] = list(instruction_overrides["language_how_to_decide"])
        if "language_other" in instruction_overrides and "other" in lq.get("criteria", {}):
            lq["criteria"]["other"]["what"] = instruction_overrides["language_other"]
        for code, telltale in (instruction_overrides.get("language_telltales") or {}).items():
            if code in lq.get("criteria", {}):
                lq["criteria"][code]["telltale_words_and_endings"] = telltale

    for qname in ("has_clause", "filler_only", "data_readout", "english_frame"):
        if qname not in qs:
            continue
        q = qs[qname]
        if f"{qname}_instructions" in instruction_overrides:
            q["instructions"] = instruction_overrides[f"{qname}_instructions"]
        if f"{qname}_true" in instruction_overrides:
            q["criteria"]["true"]["what"] = instruction_overrides[f"{qname}_true"]
        if f"{qname}_false" in instruction_overrides:
            q["criteria"]["false"]["what"] = instruction_overrides[f"{qname}_false"]

    if "hindi_or_marathi" in qs:
        hm = qs["hindi_or_marathi"]
        if "hindi_or_marathi_how_to_decide" in instruction_overrides:
            hm["instructions"]["how_to_decide"] = instruction_overrides["hindi_or_marathi_how_to_decide"]
        if "hindi_or_marathi_hi_signs" in instruction_overrides:
            hm["criteria"]["hi"]["signs"] = instruction_overrides["hindi_or_marathi_hi_signs"]
        if "hindi_or_marathi_mr_signs" in instruction_overrides:
            hm["criteria"]["mr"]["signs"] = instruction_overrides["hindi_or_marathi_mr_signs"]

    for qname, q in qs.items():
        if qname.startswith("wants_"):
            if instruction_overrides.get("wants_true_extra"):
                q["criteria"]["true"] = f"{q['criteria']['true']} {instruction_overrides['wants_true_extra']}"
            if instruction_overrides.get("wants_false_extra"):
                q["criteria"]["false"] = f"{q['criteria']['false']} {instruction_overrides['wants_false_extra']}"
        elif qname.startswith("refuses_"):
            if instruction_overrides.get("refuses_true_extra"):
                q["criteria"]["true"] = f"{q['criteria']['true']} {instruction_overrides['refuses_true_extra']}"
            if instruction_overrides.get("refuses_false_extra"):
                q["criteria"]["false"] = f"{q['criteria']['false']} {instruction_overrides['refuses_false_extra']}"

    return out


def build_jev_request(
    model_id: str, transcript: str, labels: list, *, instruction_overrides: dict | None = None
) -> dict:
    # State is the transcript only: TypeSafe documents that extra context distracts Jev.
    profile = profile_for(labels) or INDIAN_PROFILE
    questions = {
        "language": profile.language_question,
        "has_clause": profile.has_clause,
        "filler_only": profile.filler_only,
        "data_readout": profile.data_readout,
    }
    if profile is INDIAN_PROFILE and script_of(transcript) == "devanagari":
        questions["hindi_or_marathi"] = HINDI_OR_MARATHI
    questions["english_frame"] = profile.english_frame
    for code in dict.fromkeys(jev_code(label) for label in labels):
        questions[f"wants_{code}"] = _wants_question(code, profile.langs)
        questions[f"refuses_{code}"] = _refuses_question(code, profile.langs)
    payload = {"model": model_id, "state": {"turn": {"transcript": transcript}}, "questions": questions}
    return apply_instruction_overrides(payload, instruction_overrides)


def build_jev_explicit_request(
    model_id: str,
    transcript: str,
    live_transcript: str,
    agent_turn: str,
    labels: list,
    *,
    instruction_overrides: dict | None = None,
) -> dict:
    # Explicit requests hinge on the agent's question and on short replies the unbiased recognizer
    # can garble, so this state carries both transcripts and the agent turn.
    profile = profile_for(labels) or INDIAN_PROFILE
    codes = list(dict.fromkeys(jev_code(label) for label in labels))
    questions = {"language": profile.language_question, "english_frame": profile.english_frame}
    if profile is INDIAN_PROFILE and script_of(transcript) == "devanagari":
        questions["hindi_or_marathi"] = HINDI_OR_MARATHI
    turn = {"transcript": transcript, "live_transcript": live_transcript}
    state = {"turn": turn}
    if agent_turn:
        state["agent_turn"] = agent_turn
        questions["agent_offer"] = _agent_offer_question(codes, profile.langs)
        questions["says_yes"] = profile.says_yes
    for code in codes:
        questions[f"wants_{code}"] = _explicit_wants_question(code, profile.langs)
        questions[f"refuses_{code}"] = _reading_both(_refuses_question(code, profile.langs))
        if agent_turn:
            questions[f"selects_{code}"] = _selects_question(code, profile.langs)
    payload = {"model": model_id, "state": state, "questions": questions}
    return apply_instruction_overrides(payload, instruction_overrides)


def build_jev_chat_request(
    model_id: str, message: str, labels: list, explicit_only: bool = False, agent_turn: str = ""
) -> dict:
    """The voice request for a customer's typed chat message, with the language questions tuned for typed text.
    The message is the only evidence, so it fills both transcripts the explicit request reads."""
    if explicit_only:
        payload = build_jev_explicit_request(model_id, message, message, agent_turn, labels)
    else:
        payload = build_jev_request(model_id, message, labels)
    profile = profile_for(labels) or INDIAN_PROFILE
    questions = payload["questions"]
    # Every chat decision weighs substance, so a bare "ok" changes neither the language nor the script.
    questions["has_clause"] = profile.has_clause
    questions["filler_only"] = profile.filler_only
    if profile is INDIAN_PROFILE:
        questions["language"] = CHAT_LANGUAGE_QUESTION
        questions["english_frame"] = CHAT_ENGLISH_FRAME
        script = script_of(message)
        codes = {jev_code(label) for label in labels}
        # Typed Marathi is mostly in English letters; ask there only when the agent has both, since a wrong
        # Marathi answer on romanised Hindi would otherwise keep a Hindi-only agent's chat in English.
        if script == "devanagari" or (script == "latin" and {"hi", "mr"} <= codes):
            questions["hindi_or_marathi"] = CHAT_HINDI_OR_MARATHI
    return payload


def flatten_answers(answers: dict) -> dict:
    """Raw /v1/systemone answers → nouls as floats, choices as {choice, confidence, probabilities}."""
    flat = {}
    for key, answer in answers.items():
        if answer.get("type") == "noul":
            flat[key] = float(answer["noul"])
        else:
            flat[key] = {
                "choice": answer["choice"],
                "confidence": float(answer.get("confidence") or 0.0),
                "probabilities": answer.get("probabilities") or {},
            }
    return flat


def _confusable(a: str, b: str, siblings: dict = SIBLINGS) -> bool:
    return b in siblings.get(a, "").split(", ") or a in siblings.get(b, "").split(", ")


def _recent_after_last_switch(recent_turns) -> list:
    """Earlier turns as (code, seconds); a firing that switched the agent makes it and everything before it stale."""
    recent = []
    for turn in recent_turns or []:
        lang, seconds = turn[0], turn[1]
        if lang:
            recent.append((jev_code(lang), float(seconds or 0.0)))
        if len(turn) > 2 and turn[2]:
            recent = []
    return recent


def _probability(choice: dict) -> float:
    # Jev rescales a choice's confidence so a guess scores 0: 68% sure between two options reads 0.36.
    # The probability is what compares with the other answers and the switch threshold.
    return choice["probabilities"].get(choice["choice"], choice["confidence"])


def _spoken_language(a: dict, transcript: str, profile: JevProfile = INDIAN_PROFILE) -> tuple:
    """Jev's language answer, corrected by the English-frame check, the transcript's script and Hindi vs Marathi."""
    lang, lang_p = a["language"]["choice"], _probability(a["language"])
    script = script_of(transcript)
    langs, script_to_lang = profile.langs, profile.script_to_lang
    if a.get("english_frame", 0) >= ENGLISH_FRAME_MIN:
        lang, lang_p = "en", a["english_frame"]
    elif lang in langs and lang != "en" and script in script_to_lang and langs[lang]["script"] != script:
        lang = script_to_lang[script]
    if lang in ("hi", "mr") and "hindi_or_marathi" in a:
        lang, lang_p = a["hindi_or_marathi"]["choice"], _probability(a["hindi_or_marathi"])
    return lang, lang_p


def decide_from_answers(
    a: dict, transcript: str, live_transcript: str, active_label: str, labels: list, recent_turns=None
) -> dict:
    """Apply the switch rules in order: 3a, 1, 7, 4a, 6, 8. `a` is the output of flatten_answers."""
    label_of = {jev_code(label): label for label in labels}
    active = jev_code(active_label)
    supported = list(label_of)
    profile = profile_for(labels) or INDIAN_PROFILE
    langs = profile.langs
    lang, lang_p = _spoken_language(a, transcript, profile)
    detected = label_of.get(lang, lang) if lang != "other" else ""

    def refused(code):
        return refuses_language(a, code, transcript, langs)

    note = ""

    def out(target, confidence, explicit, why):
        return {
            "detected_language": detected,
            "detection_confidence": round(lang_p, 3),
            "target_language": label_of[target] if target else None,
            "target_confidence": round(confidence, 3) if target else 0.0,
            "explicit_request": explicit,
            "reasoning": f"jev: {why}{note}",
        }

    hits, total = data_tokens(transcript)
    # Jev scores a sentence wrapped around spoken numbers as a readout too; its clause still shows the language.
    jev_readout = a["data_readout"] >= DATA_STRONG and a["has_clause"] < SUBSTANTIVE_MIN
    if (total and hits / total >= 0.5) or jev_readout:
        return out(None, 0, False, "number or code readout, stay")

    named = language_named_alone(transcript, langs) if profile.language_name_alone_is_request else None
    if named in supported:
        if named == active:
            return out(None, 0, False, f"named {langs[named]['name']}, already active")
        return out(named, LANGUAGE_NAME_ALONE_CONFIDENCE, True, f"caller named {langs[named]['name']}")

    def counts(code):
        # A request that names no language must be strong: Jev scores false ones (a bare acknowledgement) at
        # 0.5-0.8, and real ones whose case ending our name lists miss at 0.94 and up.
        return names_language(transcript, code, langs) or a[f"wants_{code}"] >= UNNAMED_REQUEST_MIN

    candidates = {code: a[f"wants_{code}"] for code in supported if not refused(code)}
    wants = {code: score for code, score in candidates.items() if counts(code)}
    ignored = [langs[code]["name"] for code, score in candidates.items() if score >= REQUEST_MIN and code not in wants]
    if ignored:
        note = f" (ignored an unnamed request for {', '.join(ignored)})"
    if wants and max(wants.values()) >= REQUEST_MIN:
        target = max(wants, key=wants.get)
        if target == active:
            return out(None, 0, False, f"asked for {target}, already active")
        if wants[target] >= SWITCH_MIN:
            return out(target, wants[target], True, f"caller asked for {langs[target]['name']}")
        note += f" (request for {langs[target]['name']} below {SWITCH_MIN})"

    others = [code for code in supported if code != active]
    if profile.refusing_active_language_switches and len(others) == 1 and refused(active):
        # refused() already needs the language named and a refusal that outscores any request for it, so it
        # clears the switch bar however unsure Jev is about a soft one like 我中文不好.
        confidence = max(a[f"refuses_{active}"], SWITCH_MIN)
        return out(others[0], confidence, True, f"caller can't follow {langs[active]['name']}")

    if lang == active:
        acknowledgement = a["filler_only"] >= SUBSTANTIVE_MIN
        return out(None, 0, False, "short acknowledgement, stay" if acknowledgement else "speaking the active language")
    if lang == "other":
        return out(None, 0, False, "language unclear, stay")
    if lang not in supported:
        return out(None, 0, False, f"{langs[lang]['name']} not supported, stay")
    if refused(lang):
        return out(None, 0, False, f"caller refused {langs[lang]['name']}")

    recent = _recent_after_last_switch(recent_turns)
    live = (live_transcript or "").strip()
    tags = {code for code, seconds in recent if seconds >= DRIFT_MIN_SECONDS}
    # Rule 4a covers siblings the detector confuses; English after Hindi turns is a real change of language.
    if (
        len(tags) >= 2
        and all(code == active or _confusable(code, active, profile.siblings) for code in tags | {lang})
        and len(live.split()) >= 2
        and script_of(live) == langs[active]["script"]
    ):
        return out(None, 0, False, "tags unstable, live transcript stable, stay")

    substantive = (a["has_clause"] + (1 - a["filler_only"])) / 2
    # Drift needs this turn to say something too: a bare "Yes." or "Okay." is no evidence of a new language.
    if substantive < SUBSTANTIVE_MIN:
        return out(None, 0, False, "filler or borrowed word, stay")
    if sum(1 for code, seconds in recent if code == lang and seconds >= DRIFT_MIN_SECONDS) >= DRIFT_MIN_TURNS:
        return out(lang, lang_p, False, f"sustained {langs[lang]['name']} across turns")

    # Discounted by substance: a certain language still needs substantive >= 0.7 to clear bolna's 0.7 bar.
    return out(lang, lang_p * substantive, False, f"caller speaking {langs[lang]['name']}")


def decide_explicit_from_answers(
    a: dict, transcript: str, live_transcript: str, active_label: str, labels: list
) -> dict:
    """Explicit-only contract: switch only on a request, a capability question, or an answer to the agent's
    language question; the language being spoken never switches. Fills request_status / request_source."""
    label_of = {jev_code(label): label for label in labels}
    profile = profile_for(labels) or INDIAN_PROFILE
    langs = profile.langs
    lang, lang_p = _spoken_language(a, transcript, profile)
    heard = f"{transcript} {live_transcript or ''}"

    def refused(code):
        return refuses_language(a, code, heard, langs)

    def scored(prefix, minimum):
        return {c: a[f"{prefix}_{c}"] for c in label_of if a.get(f"{prefix}_{c}", 0) >= minimum and not refused(c)}

    offer = (a.get("agent_offer") or {}).get("choice", "none")
    picked, source = {}, "none"
    if offer != "none":
        picked = scored("selects", SELECT_MIN)
        if not picked and offer in label_of and a.get("says_yes", 0) >= YES_MIN and not refused(offer):
            picked = {offer: a["says_yes"]}
        source = "agent_prompted_selection" if picked else "none"
    if not picked:
        # Explicit mode switches on a request alone, so one that names no language must be strong.
        picked = {
            c: s
            for c, s in scored("wants", REQUEST_MIN).items()
            if names_language(heard, c, langs) or s >= UNNAMED_REQUEST_MIN
        }
        source = "direct_request" if picked else "none"

    def out(status, code=None, confidence=0.0, why=""):
        target = label_of[code] if status == "switch" else None
        return {
            "detected_language": label_of.get(lang, lang) if lang != "other" else "",
            "detection_confidence": round(lang_p, 3),
            "explicit_request": status in ("switch", "already_active"),
            "requested_language": label_of[code] if code else None,
            "target_language": target,
            "target_confidence": round(confidence, 3) if target else 0.0,
            "request_status": status,
            "request_source": source if code else "none",
            "reasoning": f"jev: {why}",
        }

    ranked = sorted(picked.items(), key=lambda item: item[1], reverse=True)
    if not ranked:
        if offer == "several" and a.get("says_yes", 0) >= YES_MIN:
            return out("ambiguous", why="yes to several offered languages")
        return out("no_request", why="no language request")
    if len(ranked) > 1 and ranked[0][1] - ranked[1][1] < CLEAR_MARGIN:
        return out("ambiguous", why="more than one language named")
    code, score = ranked[0]
    name = langs[code]["name"]
    if code == jev_code(active_label):
        return out("already_active", code, why=f"asked for {name}, already active")
    verb = "chose" if source == "agent_prompted_selection" else "asked for"
    return out("switch", code, score, f"caller {verb} {name}")


class JevLanguageSwitcher(LanguageSwitcher):
    """LanguageSwitcher backed by Jev; after repeated Jev failures the call continues on the default LLM judge."""

    def __init__(self, available_labels, run_id=None, model=None, explicit_only=False, instruction_overrides=None):
        # super().__init__ is skipped on purpose: it builds the LiteLLM judge, needed here only on fallback.
        self.available_labels = list(available_labels or [])
        self.run_id = run_id
        self.explicit_only = bool(explicit_only)
        self.instruction_overrides = dict(instruction_overrides) if instruction_overrides else None
        self.model = model or f"{JEV_MODEL_PREFIX}{DEFAULT_JEV_MODEL}"
        self._jev_model_id = self.model.removeprefix(JEV_MODEL_PREFIX)
        self.latency_ms = None
        self.hedge_won = False
        self.last_generate_errored = False
        self.usage_totals = {"input_tokens": 0, "output_tokens": 0, "cached_tokens": 0, "requests": 0}
        self.last_usage = None
        self.models_used: list = []
        self._api_key = os.getenv("TYPESAFE_API_KEY", "").strip()
        self._api_base = (os.getenv("TYPESAFE_API_BASE") or DEFAULT_JEV_API_BASE).rstrip("/")
        self.has_credentials = bool(self._api_key)
        self._is_bedrock = False
        self._session = None
        self._consecutive_failures = 0
        self._runtime_fallback_done = False

    def _http(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(headers={"Authorization": f"Bearer {self._api_key}"})
        return self._session

    def prewarm(self):
        async def _warm():
            try:
                async with self._http().get(
                    f"{self._api_base}/v1/models", timeout=aiohttp.ClientTimeout(total=5)
                ) as response:
                    await response.read()
                logger.info("JevLanguageSwitcher: connection prewarmed")
            except Exception as e:
                logger.debug(f"JevLanguageSwitcher: prewarm skipped: {e}")

        return asyncio.create_task(_warm())

    async def _post(self, payload: dict) -> dict:
        timeout_s = float(os.getenv("LANGUAGE_SWITCH_JEV_TIMEOUT_S", str(DEFAULT_JEV_TIMEOUT_S)))
        async with self._http().post(
            f"{self._api_base}/v1/systemone", json=payload, timeout=aiohttp.ClientTimeout(total=timeout_s)
        ) as response:
            response.raise_for_status()
            return await response.json()

    async def decide(
        self,
        detector_transcript: str,
        active_transcript: str,
        active_label: str,
        recent_turns: list | None = None,
        last_agent_turn: str | None = None,
    ) -> dict | None:
        if self._runtime_fallback_done:
            return await super().decide(
                detector_transcript, active_transcript, active_label, recent_turns, last_agent_turn
            )
        if not detector_transcript or not detector_transcript.strip():
            return None
        self.last_usage = None
        transcript = detector_transcript.strip()
        live = (active_transcript or "").strip()
        also_sent = None
        if self.explicit_only:
            agent_turn = (last_agent_turn or "").strip()
            payload = build_jev_explicit_request(
                self._jev_model_id,
                transcript,
                live,
                agent_turn,
                self.available_labels,
                instruction_overrides=self.instruction_overrides,
            )
            also_sent = {"live_transcript": live, **({"agent_turn": agent_turn} if agent_turn else {})}
        else:
            payload = build_jev_request(
                self._jev_model_id,
                transcript,
                self.available_labels,
                instruction_overrides=self.instruction_overrides,
            )
        start_time = time.time()
        log_meta = self._log_request(detector_transcript, start_time, also_sent)
        try:
            body = await self._post(payload)
            self._tally_usage(body.get("usage"))
            answers = flatten_answers(body["answers"])
            if self.explicit_only:
                result = decide_explicit_from_answers(answers, transcript, live, active_label, self.available_labels)
            else:
                result = decide_from_answers(
                    answers, transcript, active_transcript, active_label, self.available_labels, recent_turns
                )
        except asyncio.CancelledError:
            self._log_response({"error": "cancelled"}, log_meta, start_time)
            raise
        except Exception as e:
            logger.error(f"JevLanguageSwitcher decision error: {e}")
            self._log_response({"error": str(e)}, log_meta, start_time)
            self._note_failure()
            return None

        self._consecutive_failures = 0
        self.latency_ms = (time.time() - start_time) * 1000
        logger.info(f"JevLanguageSwitcher decision: {result} (latency_ms={self.latency_ms:.0f})")
        self._log_response(result, log_meta, start_time)
        return result

    async def decide_chat(
        self, message: str, active_label: str, recent_turns: list | None = None, last_agent_turn: str | None = None
    ) -> dict | None:
        """Judge a customer's typed chat message. Chats run on Jev only: a failure returns None and keeps the
        current language, and never moves the chat to the default LLM judge."""
        text = (message or "").strip()
        if not text:
            return None
        self.last_usage = None
        agent_turn = (last_agent_turn or "").strip() if self.explicit_only else ""
        payload = build_jev_chat_request(
            self._jev_model_id, text, self.available_labels, self.explicit_only, agent_turn
        )
        start_time = time.time()
        log_meta = self._log_request(text, start_time, {"agent_turn": agent_turn} if agent_turn else None)
        try:
            body = await self._post(payload)
            self._tally_usage(body.get("usage"))
            answers = flatten_answers(body["answers"])
            if self.explicit_only:
                result = decide_explicit_from_answers(answers, text, text, active_label, self.available_labels)
            else:
                result = decide_from_answers(answers, text, "", active_label, self.available_labels, recent_turns)
            result["substance"] = round((answers["has_clause"] + 1 - answers["filler_only"]) / 2, 3)
        except asyncio.CancelledError:
            self._log_response({"error": "cancelled"}, log_meta, start_time)
            raise
        except Exception as e:
            logger.error(f"JevLanguageSwitcher chat decision error: {e}")
            self._log_response({"error": str(e)}, log_meta, start_time)
            return None
        self.latency_ms = (time.time() - start_time) * 1000
        logger.info(f"JevLanguageSwitcher chat decision: {result} (latency_ms={self.latency_ms:.0f})")
        self._log_response(result, log_meta, start_time)
        return result

    def _note_failure(self):
        if self._runtime_fallback_done:
            return super()._note_failure()
        self._consecutive_failures += 1
        if self._consecutive_failures < RUNTIME_FALLBACK_AFTER:
            return
        default_model = f"anthropic/{DEFAULT_LANGUAGE_SWITCH_LLM}"
        key, base, version = resolve_switch_llm_credentials(default_model)
        if not key.strip():
            return
        logger.warning(
            f"JevLanguageSwitcher: {self._consecutive_failures} consecutive failures on '{self.model}' — "
            f"falling back to {default_model} for the rest of this call"
        )
        self.model = default_model
        self._llm = LiteLLM(
            model=default_model, max_tokens=200, temperature=0.0, llm_key=key, base_url=base, api_version=version
        )
        self._runtime_fallback_done = True
        self._consecutive_failures = 0

    async def aclose(self):
        if self._session is not None and not self._session.closed:
            await self._session.close()


def build_language_switcher(available_labels, run_id=None, model=None, explicit_only=False):
    """Jev judge for a `typesafe/` model on an agent whose languages all belong to one family (Indian or
    Mandarin); else the LLM judge."""
    if model and model.startswith(JEV_MODEL_PREFIX):
        if not os.getenv("TYPESAFE_API_KEY", "").strip():
            reason = "TYPESAFE_API_KEY not set"
        elif not supports_labels(available_labels):
            reason = f"labels {list(available_labels or [])} not all in one language family"
        else:
            return JevLanguageSwitcher(available_labels, run_id=run_id, model=model, explicit_only=explicit_only)
        logger.warning(f"Jev judge '{model}' not used ({reason}) — using the default LLM judge")
        model = None
    return LanguageSwitcher(available_labels=available_labels, run_id=run_id, model=model, explicit_only=explicit_only)
