"""Exercise 02: byte pair encoding (BPE) from scratch.

Read first: LLMs-from-scratch/ch02/05_bpe-from-scratch/bpe-from-scratch-simple.ipynb
(the "Byte Pair Encoding" and "Training" parts). This exercise is a smaller,
byte-level version: the base vocabulary is the 256 possible byte values, and
each merge adds one new token id (256, 257, ...).

Run the tests: uv run pytest tests/test_ex02_bpe.py
"""


# ---------------------------------------------------------------------------
# Task 1: count adjacent pairs
# ---------------------------------------------------------------------------
def get_pair_counts(ids):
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
    raise NotImplementedError("TODO: Task 1")


# ---------------------------------------------------------------------------
# Task 2: merge one pair
# ---------------------------------------------------------------------------
def merge_pair(ids, pair, new_id):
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
    raise NotImplementedError("TODO: Task 2")


# ---------------------------------------------------------------------------
# Task 3: train BPE
# ---------------------------------------------------------------------------
def train_bpe(text, num_merges):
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
    raise NotImplementedError("TODO: Task 3")


# ---------------------------------------------------------------------------
# Task 4: a full tokenizer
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

    def __init__(self, text, num_merges):
        raise NotImplementedError("TODO: Task 4")

    def encode(self, text):
        raise NotImplementedError("TODO: Task 4")

    def decode(self, ids):
        raise NotImplementedError("TODO: Task 4")
