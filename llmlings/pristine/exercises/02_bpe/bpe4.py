"""Byte pair encoding 4: a full tokenizer

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch02/05_bpe-from-scratch/bpe-from-scratch-simple.ipynb (the "Byte Pair Encoding" and "Training" parts). This exercise is a smaller, byte-level version: the base vocabulary is the 256 possible byte values, and each merge adds one new token id (256, 257, ...).

The code under "Given" comes from the earlier exercises in this topic, already
solved, so this file works on its own.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/02_bpe/bpe4.py`.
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


def train_bpe(text: str, num_merges: int) -> dict[tuple[int, int], int]:
    ids = list(text.encode("utf-8"))
    merges = {}
    for i in range(num_merges):
        if len(ids) < 2:
            break
        counts = get_pair_counts(ids)
        pair = max(counts, key=counts.get)
        merges[pair] = 256 + i
        ids = merge_pair(ids, pair, 256 + i)
    return merges


# ---------------------------------------------------------------------------
# TODO: a full tokenizer
# ---------------------------------------------------------------------------


class BPETokenizer:
    """A trained byte-level BPE tokenizer.

    Required attribute names:
        self.merges: the dict returned by train_bpe(text, num_merges)
        self.vocab: dict {token_id: bytes}. Ids 0..255 map to bytes([i]);
            each merged id maps to vocab[id_a] + vocab[id_b].

    encode(text) returns a list of ids: start from the UTF-8 bytes and apply
    the merges in the order they were learned.
    decode(ids) concatenates the bytes of each id and decodes as UTF-8
    (use errors="replace").

    Hint: build vocab by iterating over self.merges in order, since a merge
    can use ids created by earlier merges.
    """

    def __init__(self, text: str, num_merges: int) -> None:
        raise NotImplementedError("TODO")

    def encode(self, text: str) -> list[int]:
        raise NotImplementedError("TODO")

    def decode(self, ids: list[int]) -> str:
        raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import pytest


TOY = "aaabdaaabac"  # a=97, b=98, c=99, d=100


def test_vocab_grows_by_num_merges(verdict_text):
    tok = BPETokenizer(verdict_text, 50)
    assert len(tok.merges) == 50
    assert len(tok.vocab) == 256 + 50
    assert all(tok.vocab[i] == bytes([i]) for i in range(256))
    for (a, b), new_id in tok.merges.items():
        assert tok.vocab[new_id] == tok.vocab[a] + tok.vocab[b]


def test_toy_encode():
    tok = BPETokenizer(TOY, 3)
    assert tok.vocab[258] == b"aaab"
    assert tok.encode(TOY) == [258, 100, 258, 97, 99]
    assert tok.decode([258, 100]) == "aaabd"


@pytest.mark.parametrize("text", [
    "Jack embraced beauty through art and life.",
    "zebra quixotic 12345 !?",
    "unicode: café, 日本語, emoji \U0001F600",
    "",
])
def test_round_trip(verdict_text, text):
    tok = BPETokenizer(verdict_text[:5000], 100)
    ids = tok.encode(text)
    assert tok.decode(ids) == text


def test_compression(verdict_text):
    tok = BPETokenizer(verdict_text, 200)
    sample = verdict_text[:2000]
    ids = tok.encode(sample)
    assert len(ids) < 0.7 * len(sample.encode("utf-8"))
    assert any(i >= 256 for i in ids)
