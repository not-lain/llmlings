"""Quiz 1: from raw text to input embeddings

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch02/01_main-chapter-code/ch02.ipynb (sections 2.5 to 2.8). This quiz reviews topics 01 to 04.

So far you built each piece of the input pipeline on its own. This quiz puts
them together: turn the short story "The Verdict" into token ids, cut those
ids into input and target windows, and turn a batch of windows into the
token plus position embeddings that a GPT model reads.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/quizzes/quiz1.py`.
"""


import tiktoken
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# TODO: encode the text
# ---------------------------------------------------------------------------


def encode_text(text: str) -> list[int]:
    """Encode `text` with the GPT-2 BPE tokenizer and return a list of ints.

    The special token "<|endoftext|>" must be allowed, so it becomes the
    single id 50256 instead of raising an error.

    Hint: tiktoken.get_encoding("gpt2") gives the tokenizer. Its encode method
    takes an `allowed_special` set.
    """
    raise NotImplementedError("TODO")


# ---------------------------------------------------------------------------
# TODO: sliding windows of inputs and targets
# ---------------------------------------------------------------------------


def sliding_windows(token_ids: list[int], max_length: int, stride: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Cut a list of token ids into overlapping input and target windows.

    Returns (inputs, targets), two LongTensors of shape (num_windows, max_length).
    Window i starts at position start = i * stride:
        inputs[i]  = token_ids[start : start + max_length]
        targets[i] = token_ids[start + 1 : start + max_length + 1]
    so each target is its input shifted one token to the right.

    Use the same window starts as GPTDatasetV1 from the book:
    range(0, len(token_ids) - max_length, stride).

    Hint: collect the chunks in two Python lists, then turn each list into a
    tensor with torch.tensor(...).
    """
    raise NotImplementedError("TODO")


# ---------------------------------------------------------------------------
# TODO: token plus position embeddings
# ---------------------------------------------------------------------------


def embed_batch(inputs: torch.Tensor, tok_emb: nn.Embedding, pos_emb: nn.Embedding) -> torch.Tensor:
    """Turn a batch of token ids into GPT input embeddings.

    inputs:  LongTensor of shape (batch, seq_len)
    tok_emb: nn.Embedding(vocab_size, emb_dim)
    pos_emb: nn.Embedding(context_length, emb_dim), with seq_len <= context_length
    returns: tensor of shape (batch, seq_len, emb_dim)

    Hint: look up the token embeddings, look up the position embeddings for
    torch.arange(seq_len), and add them. Broadcasting adds the same position
    vectors to every row of the batch.
    """
    raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import pytest
from llms_from_scratch import ch02


def test_encode_matches_tiktoken(verdict_text):
    tokenizer = tiktoken.get_encoding("gpt2")
    ids = encode_text(verdict_text)
    assert isinstance(ids, list)
    assert ids == tokenizer.encode(verdict_text)
    assert len(ids) == 5145


def test_encode_allows_endoftext():
    ids = encode_text("Hello<|endoftext|>world")
    assert 50256 in ids


def test_windows_tiny_example():
    inputs, targets = sliding_windows(list(range(10)), max_length=4, stride=3)
    assert torch.equal(inputs, torch.tensor([[0, 1, 2, 3], [3, 4, 5, 6]]))
    assert torch.equal(targets, torch.tensor([[1, 2, 3, 4], [4, 5, 6, 7]]))
    assert inputs.dtype == torch.long


def test_windows_match_dataloader(verdict_text):
    inputs, targets = sliding_windows(encode_text(verdict_text), max_length=4, stride=4)
    loader = ch02.create_dataloader_v1(verdict_text, batch_size=len(inputs), max_length=4,
                                       stride=4, shuffle=False, drop_last=False)
    ref_inputs, ref_targets = next(iter(loader))
    assert inputs.shape == (len(loader.dataset), 4)
    assert torch.equal(inputs, ref_inputs)
    assert torch.equal(targets, ref_targets)


def test_embed_batch_matches_reference():
    torch.manual_seed(123)
    tok_emb, pos_emb = nn.Embedding(50, 6), nn.Embedding(8, 6)
    inputs = torch.randint(0, 50, (3, 5))
    out = embed_batch(inputs, tok_emb, pos_emb)
    assert out.shape == (3, 5, 6)
    expected = tok_emb(inputs) + pos_emb.weight[:5]
    assert torch.allclose(out, expected)


def test_full_pipeline_shape(verdict_text):
    # The book's example from section 2.8: batch 8, 4 tokens, 256 dimensions
    torch.manual_seed(123)
    inputs, _ = sliding_windows(encode_text(verdict_text), max_length=4, stride=4)
    batch = inputs[:8]
    tok_emb, pos_emb = nn.Embedding(50257, 256), nn.Embedding(4, 256)
    out = embed_batch(batch, tok_emb, pos_emb)
    assert out.shape == (8, 4, 256)
    assert torch.allclose(out[0, 0], tok_emb.weight[batch[0, 0]] + pos_emb.weight[0])
