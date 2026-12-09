"""Tokenization 1: split text into tokens

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch02/01_main-chapter-code/ch02.ipynb (sections 2.2 to 2.4).

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/01_tokenization/tokenizer1.py`.
"""


import re


# The book's split pattern: punctuation, double dashes, and whitespace are
# separate pieces (the capture group keeps them in the output of re.split).
SPLIT_PATTERN = r'([,.:;?_!"()\']|--|\s)'


# ---------------------------------------------------------------------------
# TODO: split text into tokens
# ---------------------------------------------------------------------------


def split_text(text: str) -> list[str]:
    """Split `text` into word and punctuation tokens.

    Args:
        text: a string.

    Returns:
        A list of non-empty strings with whitespace removed, for example
        "Hello, world. Is this-- a test?" ->
        ["Hello", ",", "world", ".", "Is", "this", "--", "a", "test", "?"].

    Hint: re.split(SPLIT_PATTERN, text), then strip each piece and drop the
    empty ones.
    """
    raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import pytest


def test_split_example():
    assert split_text("Hello, world. Is this-- a test?") == [
        "Hello", ",", "world", ".", "Is", "this", "--", "a", "test", "?"]


def test_split_verdict(verdict_text):
    tokens = split_text(verdict_text)
    assert len(tokens) == 4690
    assert tokens[:6] == ["I", "HAD", "always", "thought", "Jack", "Gisburn"]
    assert all(t and t == t.strip() for t in tokens)
