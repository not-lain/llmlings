"""Exercise 01: a simple word-level tokenizer.

Read first: LLMs-from-scratch/ch02/01_main-chapter-code/ch02.ipynb (sections 2.2 to 2.4).

Run the tests: uv run pytest tests/test_ex01_tokenizer.py
"""

import re

# The book's split pattern: punctuation, double dashes, and whitespace are
# separate pieces (the capture group keeps them in the output of re.split).
SPLIT_PATTERN = r'([,.:;?_!"()\']|--|\s)'


# ---------------------------------------------------------------------------
# Task 1: split text into tokens
# ---------------------------------------------------------------------------
def split_text(text):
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
    raise NotImplementedError("TODO: Task 1")


# ---------------------------------------------------------------------------
# Task 2: build a vocabulary
# ---------------------------------------------------------------------------
def build_vocab(text, special_tokens=()):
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
    raise NotImplementedError("TODO: Task 2")


# ---------------------------------------------------------------------------
# Task 3: SimpleTokenizerV1
# ---------------------------------------------------------------------------
class SimpleTokenizerV1:
    """Encode text to ids and decode ids back to text.

    Required attribute names:
        self.str_to_int: the vocab dict {token_str: token_id}
        self.int_to_str: the inverse dict {token_id: token_str}

    encode(text) returns a list of ids (unknown words raise KeyError).
    decode(ids) joins the tokens with spaces, then removes the space before
    punctuation, so "Hello , world ." becomes "Hello, world.".

    Hint: for decode, re.sub(r'\\s+([,.?!"()\\'])', r'\\1', text).
    """

    def __init__(self, vocab):
        raise NotImplementedError("TODO: Task 3")

    def encode(self, text):
        raise NotImplementedError("TODO: Task 3")

    def decode(self, ids):
        raise NotImplementedError("TODO: Task 3")


# ---------------------------------------------------------------------------
# Task 4: SimpleTokenizerV2 with special tokens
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

    def __init__(self, vocab):
        raise NotImplementedError("TODO: Task 4")

    def encode(self, text):
        raise NotImplementedError("TODO: Task 4")

    def decode(self, ids):
        raise NotImplementedError("TODO: Task 4")
