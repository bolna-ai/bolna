"""Chinese has no spaces between words, so word counts (barge-in thresholds, the code-readout check) count
each Chinese character as a word. Text without Chinese counts exactly as before."""

import pytest

from bolna.helpers.utils import spoken_word_count, word_tokens


@pytest.mark.parametrize(
    "text, expected",
    [
        ("hello there", 2),
        ("I  can", 3),  # split(" ") behaviour kept for text without Chinese
        ("", 1),
        ("मेरा बिल कब आएगा", 4),
        ("我知道了", 4),
        ("OK 我明天再打", 6),
        ("对对对。", 3),  # Chinese punctuation is not a word
        ("嗯。", 1),
        ("对对对，好的，谢谢。", 7),
    ],
)
def test_spoken_word_count(text, expected):
    assert spoken_word_count(text) == expected


def test_word_tokens_split_chinese_into_characters_and_keep_other_runs():
    assert word_tokens("我要订3张票，明天") == ["我", "要", "订", "3", "张", "票", "明", "天"]
    assert word_tokens("order A12345 now") == ["order", "A12345", "now"]
    assert word_tokens("") == []
