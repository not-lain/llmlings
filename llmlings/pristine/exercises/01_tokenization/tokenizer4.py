"""Tokenization 4: SimpleTokenizerV2 with special tokens

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch02/01_main-chapter-code/ch02.ipynb (sections 2.2 to 2.4).

The code under "Given" comes from the earlier exercises in this topic, already
solved, so this file works on its own.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/01_tokenization/tokenizer4.py`.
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


class SimpleTokenizerV1:
    def __init__(self, vocab: dict[str, int]) -> None:
        self.str_to_int = vocab
        self.int_to_str = {i: s for s, i in vocab.items()}

    def encode(self, text: str) -> list[int]:
        return [self.str_to_int[s] for s in split_text(text)]

    def decode(self, ids: list[int]) -> str:
        text = " ".join(self.int_to_str[i] for i in ids)
        return re.sub(r'\s+([,.?!"()\'])', r'\1', text)


# ---------------------------------------------------------------------------
# TODO: SimpleTokenizerV2 with special tokens
# ---------------------------------------------------------------------------


class SimpleTokenizerV2:
    """Like V1, but unknown words map to "<|unk|>" instead of failing.

    The vocab must contain "<|unk|>" (build it with
    build_vocab(text, ["<|endoftext|>", "<|unk|>"])). "<|endoftext|>" in the
    input is kept as a single token, because the split pattern does not
    break it apart.

    Required attribute names: self.str_to_int, self.int_to_str.

    Hint: replace each token that is not in the vocab by "<|unk|>" before
    looking up the ids. decode works exactly like V1.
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


SPECIALS = ["<|endoftext|>", "<|unk|>"]


def test_unknown_and_endoftext(verdict_text):
    tok = SimpleTokenizerV2(build_vocab(verdict_text, SPECIALS))
    text = "Hello, do you like tea? <|endoftext|> In the sunlit terraces of the palace."
    ids = tok.encode(text)
    assert ids == [1131, 5, 355, 1126, 628, 975, 10, 1130, 55, 988, 956, 984,
                   722, 988, 1131, 7]
    assert tok.decode(ids) == (
        "<|unk|>, do you like tea? <|endoftext|> In the sunlit terraces of the <|unk|>.")


def test_known_text_round_trips(verdict_text):
    tok = SimpleTokenizerV2(build_vocab(verdict_text, SPECIALS))
    text = "I had always thought Jack Gisburn rather a cheap genius."
    ids = tok.encode(text)
    assert 1131 not in ids
    assert tok.decode(ids) == text
