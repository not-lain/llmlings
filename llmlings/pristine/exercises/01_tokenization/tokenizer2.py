"""Tokenization 2: build a vocabulary

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch02/01_main-chapter-code/ch02.ipynb (sections 2.2 to 2.4).

The code under "Given" comes from the earlier exercises in this topic, already
solved, so this file works on its own.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/01_tokenization/tokenizer2.py`.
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


# ---------------------------------------------------------------------------
# TODO: build a vocabulary
# ---------------------------------------------------------------------------


def build_vocab(text: str, special_tokens: Sequence[str] = ()) -> dict[str, int]:
    """Map every unique token of `text` to an integer id.

    Args:
        text: the training text.
        special_tokens: extra tokens (e.g. "<|endoftext|>", "<|unk|>") to add
            after the regular tokens, in the given order.

    Returns:
        A dict {token_str: token_id}. Regular tokens are sorted
        alphabetically and get ids 0, 1, 2, ...; special tokens follow.

    Hint: sorted(set(split_text(text))), then enumerate.
    """
    raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import pytest


SPECIALS = ["<|endoftext|>", "<|unk|>"]


def test_vocab_size(verdict_text):
    vocab = build_vocab(verdict_text)
    assert len(vocab) == 1130
    assert sorted(vocab.values()) == list(range(1130))


def test_vocab_sorted_and_specials_last(verdict_text):
    vocab = build_vocab(verdict_text, SPECIALS)
    assert len(vocab) == 1132
    assert vocab["<|endoftext|>"] == 1130
    assert vocab["<|unk|>"] == 1131
    regular = sorted((i, s) for s, i in vocab.items() if i < 1130)
    assert [s for _, s in regular] == sorted(s for _, s in regular)
    assert vocab["!"] == 0
