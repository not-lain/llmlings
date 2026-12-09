"""Mixture of experts 2: top-k routing

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/07_moe/README.md, then compare https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/07_moe/gpt_with_kv_ffn.py with https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/07_moe/gpt_with_kv_moe.py (class MoEFeedForward) and read https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/07_moe/memory_estimator_moe.py.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/17_moe/moe2.py`.
"""


import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# TODO: top-k routing
# ---------------------------------------------------------------------------


def route(scores: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Pick the top-k experts per token and weight them.

    Args:
        scores: router logits of shape (..., num_experts).
        k: experts per token.

    Returns:
        (topk_probs, topk_indices), each of shape (..., k). topk_probs is a
        softmax over the k selected logits only, so it sums to 1 per token.

    Hint: torch.topk, then torch.softmax on its values.
    """
    raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import importlib.util
from pathlib import Path
import pytest


def test_route():
    torch.manual_seed(0)
    scores = torch.randn(2, 5, 6)
    probs, idx = route(scores, 3)
    assert probs.shape == idx.shape == (2, 5, 3)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(2, 5))
    assert torch.equal(idx, scores.topk(3, dim=-1).indices)
    assert torch.allclose(probs, torch.softmax(scores.topk(3, dim=-1).values, dim=-1))


def test_route_ignores_unselected_logits():
    a = torch.tensor([[3.0, 1.0, -2.0, 0.5]])
    b = torch.tensor([[3.0, 1.0, -9.0, -7.0]])
    assert torch.allclose(route(a, 2)[0], route(b, 2)[0])
