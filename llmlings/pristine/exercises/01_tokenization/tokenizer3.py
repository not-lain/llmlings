"""Tokenization 3: SimpleTokenizerV1

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch02/01_main-chapter-code/ch02.ipynb (sections 2.2 to 2.4).

The code under "Given" comes from the earlier exercises in this topic, already
solved, so this file works on its own.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/01_tokenization/tokenizer3.py`.
"""


import re
from collections.abc import Sequence


# The book's split pattern: punctuation, double dashes, and whitespace are
# separate pieces (the capture group keeps them in the output of re.split).
SPLIT_PATTERN = r'([,.:;?_!"()\']|--|\s)'


# ---------------------------------------------------------------------------
# Given: solved in earlier exercises
# ---------------------------------------------------------------------------


def split_text(text: str) -> list[str]:
    return [item.strip() for item in re.split(SPLIT_PATTERN, text) if item.strip()]


def build_vocab(text: str, special_tokens: Sequence[str] = ()) -> dict[str, int]:
    tokens = sorted(set(split_text(text))) + list(special_tokens)
    return {token: i for i, token in enumerate(tokens)}


# ---------------------------------------------------------------------------
# TODO: SimpleTokenizerV1
# ---------------------------------------------------------------------------


class SimpleTokenizerV1:
    """Encode text to ids and decode ids back to text.

    Required attribute names:
        self.str_to_int: the vocab dict {token_str: token_id}
        self.int_to_str: the inverse dict {token_id: token_str}

    encode(text) returns a list of ids (unknown words raise KeyError).
    decode(ids) joins the tokens with spaces, then removes the space before
    punctuation, so "Hello , world ." becomes "Hello, world.".

    Hint: for decode, re.sub(r'\\s+([,.?!"()\\'])', r'\\1', text).
    """

    def __init__(self, vocab: dict[str, int]) -> None:
        raise NotImplementedError("TODO")

    def encode(self, text: str) -> list[int]:
        raise NotImplementedError("TODO")

    def decode(self, ids: list[int]) -> str:
        raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import pytest


def test_encode_matches_book(verdict_text):
    tok = SimpleTokenizerV1(build_vocab(verdict_text))
    text = """"It's the last he painted, you know,"
           Mrs. Gisburn said with pardonable pride."""
    assert tok.encode(text) == [1, 56, 2, 850, 988, 602, 533, 746, 5, 1126, 596,
                                5, 1, 67, 7, 38, 851, 1108, 754, 793, 7]


def test_decode_fixes_punctuation(verdict_text):
    tok = SimpleTokenizerV1(build_vocab(verdict_text))
    text = "Mrs. Gisburn said, with pardonable pride, that it was the last!"
    assert tok.decode(tok.encode(text)) == text
    # The book's decode is lossy around apostrophes: "It's" comes back as "It' s".
    assert tok.decode(tok.encode("It's the last")) == "It' s the last"
    assert set(tok.int_to_str) == set(range(1130))


def test_unknown_word_raises(verdict_text):
    tok = SimpleTokenizerV1(build_vocab(verdict_text))
    with pytest.raises(KeyError):
        tok.encode("Hello, do you like tea?")
