"""Byte pair encoding 3: train BPE

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch02/05_bpe-from-scratch/bpe-from-scratch-simple.ipynb (the "Byte Pair Encoding" and "Training" parts). This exercise is a smaller, byte-level version: the base vocabulary is the 256 possible byte values, and each merge adds one new token id (256, 257, ...).

The code under "Given" comes from the earlier exercises in this topic, already
solved, so this file works on its own.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/02_bpe/bpe3.py`.
"""


# ---------------------------------------------------------------------------
# Given: solved in earlier exercises
# ---------------------------------------------------------------------------


def get_pair_counts(ids: list[int]) -> dict[tuple[int, int], int]:
    counts = {}
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + 1
    return counts


def merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


# ---------------------------------------------------------------------------
# TODO: train BPE
# ---------------------------------------------------------------------------


def train_bpe(text: str, num_merges: int) -> dict[tuple[int, int], int]:
    """Learn `num_merges` merges from `text`.

    Args:
        text: the training string. Start from list(text.encode("utf-8")).
        num_merges: how many merges to learn.

    Returns:
        A dict {(id_a, id_b): new_id} in the order the merges were learned.
        The i-th merge gets new_id = 256 + i. At each step merge the most
        frequent pair (ties: the pair seen first). Stop early only if fewer
        than two ids are left.

    Hint: max(counts, key=counts.get) returns the first key with the
    highest count. Use get_pair_counts and merge_pair.
    """
    raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import pytest


TOY = "aaabdaaabac"  # a=97, b=98, c=99, d=100


def test_known_merges_on_toy_corpus():
    merges = train_bpe(TOY, 3)
    assert list(merges.items()) == [((97, 97), 256), ((256, 97), 257), ((257, 98), 258)]


def test_stops_when_nothing_left():
    # "aaaa" -> [256, 256] -> [257]; no more pairs after two merges.
    assert train_bpe("aaaa", 10) == {(97, 97): 256, (256, 256): 257}
