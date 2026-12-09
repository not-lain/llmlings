"""Decoding 2: top-k filtering

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/01_main-chapter-code/ch05.ipynb (section 5.3).

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/08_decoding/decoding2.py`.
"""


import torch


# ---------------------------------------------------------------------------
# TODO: top-k filtering
# ---------------------------------------------------------------------------


def top_k_filter(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    """Keep the `top_k` largest logits per row and set the rest to -inf.

    Args:
        logits: FloatTensor of shape (batch, vocab_size).
        top_k: int, 1 <= top_k <= vocab_size.

    Returns:
        A new tensor of the same shape. Do not modify `logits` in place.

    Hint: torch.topk gives the k largest values; the last one (top_logits[:, -1])
    is the threshold. torch.where(logits < threshold[:, None], -inf, logits).
    Logits tied with the threshold are kept.
    """
    raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import pytest
from llms_from_scratch import ch05
from llms_from_scratch.ch04 import GPTModel


def test_book_example():
    logits = torch.tensor([[4.51, 0.89, -1.90, 6.75, 1.63, -1.62, -1.89, 6.28, 1.79]])
    inf = float("-inf")
    expected = torch.tensor([[4.51, inf, inf, 6.75, inf, inf, inf, 6.28, inf]])
    out = top_k_filter(logits, 3)
    assert torch.equal(out, expected)
    assert logits[0, 1] == 0.89  # input unchanged


def test_batched_rows_are_independent():
    torch.manual_seed(0)
    logits = torch.randn(4, 20)
    out = top_k_filter(logits, 5)
    for row, filtered in zip(logits, out):
        keep = set(torch.topk(row, 5).indices.tolist())
        assert set(torch.isfinite(filtered).nonzero().flatten().tolist()) == keep
