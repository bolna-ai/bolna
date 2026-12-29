"""A LiteLLM reply ends with one end-of-stream marker even when its last flush leaves the buffer empty.

A streaming synthesizer flushes the turn only when it sees that marker.
"""

from unittest.mock import patch

import pytest
from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices

from bolna.llms import LiteLLM


async def reply_chunks(pieces):
    async def stream():
        for piece in pieces:
            yield ModelResponseStream(choices=[StreamingChoices(delta=Delta(content=piece))])

    async def acompletion(**kwargs):
        return stream()

    llm = LiteLLM(model="groq/llama-3.3-70b-versatile", llm_key="k", buffer_size=10)
    with patch("bolna.llms.litellm.acompletion", side_effect=acompletion):
        return [
            c async for c in llm.generate_stream([{"role": "user", "content": "hi"}], synthesize=True, meta_info={})
        ]


@pytest.mark.parametrize(
    "pieces, spoken",
    [
        (["See you tomorrow "], "See you tomorrow"),
        (["明日の午前十時にお待ちしております。"], "明日の午前十時にお待ちしております。"),
    ],
    ids=["ends-with-a-space", "written-without-spaces"],
)
async def test_the_marker_is_sent_when_no_words_are_left(pieces, spoken):
    chunks = await reply_chunks(pieces)

    assert " ".join(c.data for c in chunks if c.data.strip()) == spoken
    assert [c.end_of_stream for c in chunks] == [False] * (len(chunks) - 1) + [True]


async def test_words_left_in_the_buffer_carry_the_marker():
    chunks = await reply_chunks(["See you tomorrow"])

    assert [(c.data, c.end_of_stream) for c in chunks] == [("See you", False), ("tomorrow", True)]
