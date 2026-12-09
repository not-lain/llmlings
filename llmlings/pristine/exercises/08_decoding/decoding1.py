"""Decoding 1: temperature scaling

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/01_main-chapter-code/ch05.ipynb (section 5.3).

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/08_decoding/decoding1.py`.
"""


import torch


# ---------------------------------------------------------------------------
# TODO: temperature scaling
# ---------------------------------------------------------------------------


def softmax_with_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Return softmax(logits / temperature) over the last dimension.

    Args:
        logits: FloatTensor of shape (..., vocab_size).
        temperature: float > 0. Values below 1 sharpen the distribution,
            values above 1 flatten it.

    Returns:
        FloatTensor of the same shape whose last dimension sums to 1.
    """
    raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import pytest
from llms_from_scratch import ch05
from llms_from_scratch.ch04 import GPTModel


def test_temperature_one_is_softmax():
    logits = torch.tensor([[4.51, 0.89, -1.90, 6.75, 1.63]])
    assert torch.allclose(softmax_with_temperature(logits, 1.0), torch.softmax(logits, dim=-1))


def test_sharpens_and_flattens():
    logits = torch.tensor([4.51, 0.89, -1.90, 6.75, 1.63, -1.62, -1.89, 6.28, 1.79])
    cold = softmax_with_temperature(logits, 0.1)
    hot = softmax_with_temperature(logits, 5.0)
    base = torch.softmax(logits, dim=-1)
    assert torch.allclose(cold.sum(), torch.tensor(1.0)) and torch.allclose(hot.sum(), torch.tensor(1.0))
    assert cold.max() > base.max() > hot.max()
    assert cold.argmax() == hot.argmax() == base.argmax()
