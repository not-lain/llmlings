"""Data loading 1: tiktoken's GPT-2 tokenizer

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch02/01_main-chapter-code/ch02.ipynb (sections 2.5 and 2.6).

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/03_data_loading/dataloader1.py`.
"""


import tiktoken
import torch
from torch.utils.data import DataLoader, Dataset


# ---------------------------------------------------------------------------
# TODO: tiktoken's GPT-2 tokenizer
# ---------------------------------------------------------------------------


def gpt2_encode(text: str) -> list[int]:
    """Encode `text` with the GPT-2 BPE tokenizer.

    Args:
        text: a string, possibly containing "<|endoftext|>".

    Returns:
        A list of ints. "<|endoftext|>" must become the single id 50256.

    Hint: tiktoken.get_encoding("gpt2"), and pass
    allowed_special={"<|endoftext|>"} to encode (it raises otherwise).
    """
    raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import pytest


@pytest.fixture(scope="module")
def gpt2() -> tiktoken.Encoding:
    return tiktoken.get_encoding("gpt2")


def test_matches_tiktoken(gpt2):
    text = "Hello, do you like tea? <|endoftext|> In the sunlit terraces of someunknownPlace."
    ids = gpt2_encode(text)
    assert ids == gpt2.encode(text, allowed_special={"<|endoftext|>"})
    assert ids.count(50256) == 1
    assert gpt2.decode(ids) == text


def test_verdict_length(verdict_text):
    assert len(gpt2_encode(verdict_text)) == 5145
