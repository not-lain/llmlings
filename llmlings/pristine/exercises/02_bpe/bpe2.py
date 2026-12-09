"""Byte pair encoding 2: merge one pair

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch02/05_bpe-from-scratch/bpe-from-scratch-simple.ipynb (the "Byte Pair Encoding" and "Training" parts). This exercise is a smaller, byte-level version: the base vocabulary is the 256 possible byte values, and each merge adds one new token id (256, 257, ...).

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/02_bpe/bpe2.py`.
"""


# ---------------------------------------------------------------------------
# TODO: merge one pair
# ---------------------------------------------------------------------------


def merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every non-overlapping occurrence of `pair` in `ids` by `new_id`.

    Args:
        ids: a list of ints.
        pair: a tuple (id_a, id_b).
        new_id: the int that replaces the pair.

    Returns:
        A new list. Scan left to right, so [5, 5, 5] with pair (5, 5)
        becomes [new_id, 5].
        Example: merge_pair([1, 2, 3, 1, 2], (1, 2), 9) -> [9, 3, 9].

    Hint: walk with an index i; if ids[i], ids[i + 1] equals pair, append
    new_id and skip two, else append ids[i] and skip one.
    """
    raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import pytest


def test_merge_pair():
    assert merge_pair([1, 2, 3, 1, 2], (1, 2), 9) == [9, 3, 9]
    assert merge_pair([5, 5, 5], (5, 5), 9) == [9, 5]
    assert merge_pair([1, 2], (2, 1), 9) == [1, 2]
    assert merge_pair([], (1, 2), 9) == []
