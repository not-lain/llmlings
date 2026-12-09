"""Byte pair encoding 1: count adjacent pairs

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch02/05_bpe-from-scratch/bpe-from-scratch-simple.ipynb (the "Byte Pair Encoding" and "Training" parts). This exercise is a smaller, byte-level version: the base vocabulary is the 256 possible byte values, and each merge adds one new token id (256, 257, ...).

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/02_bpe/bpe1.py`.
"""


# ---------------------------------------------------------------------------
# TODO: count adjacent pairs
# ---------------------------------------------------------------------------


def get_pair_counts(ids: list[int]) -> dict[tuple[int, int], int]:
    """Count how often each adjacent pair of ids occurs.

    Args:
        ids: a list of ints.

    Returns:
        A dict {(id_a, id_b): count}. Its keys must be in order of first
        occurrence (a plain dict keeps insertion order), so that ties in
        training are broken by the pair that appears first.
        Example: [1, 2, 3, 1, 2] -> {(1, 2): 2, (2, 3): 1, (3, 1): 1}.

    Hint: zip(ids, ids[1:]) yields the adjacent pairs.
    """
    raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import pytest


def test_pair_counts():
    counts = get_pair_counts([1, 2, 3, 1, 2])
    assert counts == {(1, 2): 2, (2, 3): 1, (3, 1): 1}
    assert list(counts) == [(1, 2), (2, 3), (3, 1)]
    assert get_pair_counts([7]) == {}
