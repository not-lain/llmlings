"""Data loading 2: sliding windows over a token list

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch02/01_main-chapter-code/ch02.ipynb (sections 2.5 and 2.6).

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/03_data_loading/dataloader2.py`.
"""


import tiktoken
import torch
from torch.utils.data import DataLoader, Dataset


# ---------------------------------------------------------------------------
# TODO: sliding windows over a token list
# ---------------------------------------------------------------------------


def sliding_windows(token_ids: list[int], max_length: int, stride: int) -> list[tuple[list[int], list[int]]]:
    """Cut `token_ids` into (input, target) pairs for next-token prediction.

    Args:
        token_ids: a list of ints.
        max_length: number of tokens per input chunk.
        stride: how far the window moves between chunks.

    Returns:
        A list of (input_chunk, target_chunk) tuples of lists. Chunk k starts
        at i = k * stride; input = token_ids[i:i + max_length] and target is
        the same window shifted right by one. Follow the book exactly: the
        start positions are range(0, len(token_ids) - max_length, stride).

    Hint: the target for position j is the token at position j + 1.
    """
    raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import pytest


def test_small_example():
    windows = sliding_windows(list(range(10)), max_length=4, stride=3)
    assert windows == [
        ([0, 1, 2, 3], [1, 2, 3, 4]),
        ([3, 4, 5, 6], [4, 5, 6, 7]),
    ]


@pytest.mark.parametrize("n, max_length, stride", [(10, 4, 1), (10, 4, 4), (37, 5, 2), (5, 5, 1)])
def test_count_and_shift(n, max_length, stride):
    ids = list(range(100, 100 + n))
    windows = sliding_windows(ids, max_length, stride)
    assert len(windows) == len(range(0, n - max_length, stride))
    for k, (x, y) in enumerate(windows):
        assert len(x) == len(y) == max_length
        assert x[0] == ids[k * stride]
        assert x[1:] == y[:-1]
