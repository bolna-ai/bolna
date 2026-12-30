"""A narrated tool call's end is found reading a streamed reply once: at every chunk it is the end a read of the whole
reply so far gives, and both stream loops go on to speak what follows the call."""

import random
import re

import pytest

from bolna.llms import AzureLLM, OpenAiLLM
from bolna.llms.openai_base import NarratedCallEnd
from tests.test_schema_forced_tool_call import MSGS, Backend, sse

CALL = 'functions.lookup({"id": 1})'
LEADS = ["", "", " ", "\n  ", "{", ' {"a": ', "Sure. ", "x", "\u00a0{"]
PREFIXES = ["functions.", "functions.", "functions", "Functions.", "functions.functions.", "fufunctions.", ""]
NAMES = ["lookup", "lookup", "a1", "_", "", "caf\u00e9", "\u0928\u092e", "x" * 300, "functions"]
GAPS = ["", "", " ", "\n", "\u2028", " " * 300, "."]
BODY = ["(", ")", "{", "}", "[", "]", '"', "'", "\\", ";", "a", " ", "functions.b(", "functions.", "})", ")}", '")']

LOOKUP, SAVE = "lookup_order", "save_note"
API_TOOLS = {
    "tools": [
        {"type": "function", "function": {"name": name, "description": "A tool.", "parameters": {"type": "object"}}}
        for name in (LOOKUP, SAVE)
    ],
    "tools_params": {name: {"url": f"https://tool.test/{name}", "method": "POST"} for name in (LOOKUP, SAVE)},
}


def end_in_whole_text(text):
    """The call's end found by reading all of a text from its start."""
    opener = re.search(r"functions\.\w+\s*[({]", text)
    if opener:
        start = opener.end() - 1
    elif text.lstrip().startswith("{"):
        start = text.index("{")
    else:
        return -1
    depth = 0
    in_string = escaped = False
    for i in range(start, len(text)):
        if in_string:
            if escaped:
                escaped = False
            elif text[i] == "\\":
                escaped = True
            elif text[i] == '"':
                in_string = False
        elif text[i] == '"':
            in_string = True
        elif text[i] in "({":
            depth += 1
        elif text[i] in ")}":
            depth -= 1
            if depth == 0:
                end = i + 1
                return end + 1 if end < len(text) and text[end] == ";" else end
    return -1


def a_reply(rng):
    """A reply that usually holds a narrated call, cut off or closed, with brackets, quotes and openers around it."""
    opener = rng.choice(PREFIXES) + rng.choice(NAMES) + rng.choice(GAPS)
    body = "".join(rng.choice(BODY) for _ in range(rng.randint(0, 12)))
    return rng.choice(LEADS) + opener + rng.choice(["(", "{", "", "["]) + body


def pieces_of(text, rng):
    sizes = [1, 1, 2, 3, 5, 8, 13, 40] if len(text) < 120 else [1, 9, 40, 299, 301, 600]
    while text:
        size = rng.choice(sizes)
        yield text[:size]
        text = text[size:]


class CountedText(str):
    """A piece of a reply that counts the characters read from it one at a time."""

    reads = 0

    def __getitem__(self, index):
        if isinstance(index, int):
            self.reads += 1
        return str.__getitem__(self, index)

    def __iter__(self):
        for char in str.__iter__(self):
            self.reads += 1
            yield char


def test_every_way_of_cutting_a_reply_finds_the_end_a_whole_read_does():
    rng = random.Random(7)
    for _ in range(3000):
        text = a_reply(rng)
        scan, read = NarratedCallEnd(), ""
        for piece in pieces_of(text, rng):
            read += piece
            expected = end_in_whole_text(read)
            assert scan.feed(piece) == expected, (text, read)
            if expected != -1:
                break


@pytest.mark.parametrize(
    "reply, end",
    [
        (CALL + " One moment.", len(CALL)),
        (CALL + "; One moment.", len(CALL) + 1),
        ("Sure. " + CALL, len("Sure. " + CALL)),
        ('  {"type": "lookup"} done', len('  {"type": "lookup"}')),
        ("{type: " + CALL + "}", len("{type: " + CALL)),
        ('functions.lookup({"note": ")}"})', len('functions.lookup({"note": ")}"})')),
        ('functions.lookup({"note": "a \\" b)"})', len('functions.lookup({"note": "a \\" b)"})')),
        ('functions.save_note {"note": "x"} Saved.', len('functions.save_note {"note": "x"}')),
        (
            'functions.save_note({"tags": ["a"], "note": "x"}) Saved.',
            len('functions.save_note({"tags": ["a"], "note": "x"})'),
        ),
        ("functions.save_note({'a': ')'}) Saved.", len("functions.save_note({'a': ')'}")),
        (
            "functions." + "x" * 5000 + "\n" * 5000 + "({}) Saved.",
            len("functions." + "x" * 5000 + "\n" * 5000 + "({})"),
        ),
        ("functions.caf\u00e9({}) Saved.", len("functions.caf\u00e9({})")),
        ("functions.1st({}) Saved.", len("functions.1st({})")),
        ("functions.lookup({}) ; Saved.", len("functions.lookup({})")),
        ('functions.lookup({"path": "a\\\\"}) Saved.', len('functions.lookup({"path": "a\\\\"})')),
        ("functions.get-order({})", -1),
        ("functions.unctions.lookup({})", -1),
        ("functions.lookup is the tool", -1),
        ("functions.lookup now({})", -1),
        ('functions.lookup({"id": 1', -1),
        ("Functions.lookup({})", -1),
        ("functions.({})", -1),
        ("One moment.", -1),
    ],
)
def test_a_call_ends_at_its_closing_bracket(reply, end):
    assert NarratedCallEnd().feed(reply) == end


def test_a_backslash_ending_one_piece_escapes_the_quote_opening_the_next():
    scan = NarratedCallEnd()

    assert scan.feed('functions.save_note({"note": "a\\') == -1
    assert scan.feed('")"})') == len('functions.save_note({"note": "a\\")"})')


@pytest.mark.parametrize("opening", ['functions.lookup({"note": "', '{"note": "', "functions.lookup said the agent "])
def test_a_piece_is_read_without_rereading_what_came_before(opening):
    scan = NarratedCallEnd()
    pieces = [CountedText(opening)] + [CountedText("word) " * 20) for _ in range(500)]

    assert {scan.feed(piece) for piece in pieces} == {-1}
    assert sum(piece.reads for piece in pieces) <= 2 * sum(len(piece) for piece in pieces)
    assert not any(isinstance(kept, str) for kept in vars(scan).values())


def _openai():
    llm = OpenAiLLM(model="gpt-4.1-mini", llm_key="k", api_tools=API_TOOLS)
    llm._base_url_validated = True
    return llm


def _azure():
    return AzureLLM(model="gpt-4.1-mini", llm_key="k", base_url="https://x.openai.azure.com", api_tools=API_TOOLS)


async def _turn(llm, text, piece):
    """The tools a reply streamed in pieces calls, and what of it is spoken."""
    pieces = [sse({"content": text[i : i + piece]}) for i in range(0, len(text), piece)]
    llm.async_client = Backend(
        [sse({"role": "assistant", "content": ""})] + pieces + [sse(finish_reason="stop")]
    ).client()
    chunks = [chunk async for chunk in llm.generate_stream(MSGS, meta_info={"sequence_id": 1})]
    spoken = " ".join(c.data for c in chunks if isinstance(c.data, str) and not c.is_function_call)
    return [c.data.called_fun for c in chunks if c.is_function_call], " ".join(spoken.split())


@pytest.mark.parametrize("llm", [_openai, _azure])
@pytest.mark.parametrize("piece", [1, 5, 400])
async def test_a_stream_speaks_what_follows_a_narrated_call(llm, piece):
    reply = f'One moment. functions.{LOOKUP}({{"id": "A1"}}) I am checking that order for you right now.'

    assert await _turn(llm(), reply, piece) == ([LOOKUP], "One moment. I am checking that order for you right now.")


@pytest.mark.parametrize("llm", [_openai, _azure])
@pytest.mark.parametrize("piece", [1, 5])
async def test_a_stream_reads_each_narrated_call_from_its_own_start(llm, piece):
    reply = f'functions.{LOOKUP}({{"id": "A1"}}) Noted. functions.{SAVE}({{"id": "B2"}}) Is there anything else today?'

    assert await _turn(llm(), reply, piece) == ([SAVE], "Noted. Is there anything else today?")
