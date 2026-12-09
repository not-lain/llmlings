"""Mixture of experts 1: total vs active parameters

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/07_moe/README.md, then compare https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/07_moe/gpt_with_kv_ffn.py with https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/07_moe/gpt_with_kv_moe.py (class MoEFeedForward) and read https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/07_moe/memory_estimator_moe.py.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/17_moe/moe1.py`.
"""


import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# TODO: total vs active parameters
# ---------------------------------------------------------------------------


def moe_param_counts(emb_dim: int, hidden_dim: int, num_experts: int, num_experts_per_tok: int) -> tuple[int, int]:
    """Parameter counts of one SwiGLU MoE layer (no biases).

    Args:
        emb_dim, hidden_dim: sizes of each expert (fc1, fc2: emb->hidden,
            fc3: hidden->emb).
        num_experts: experts in the layer.
        num_experts_per_tok: experts each token is routed to (top-k).

    Returns:
        (total, active): total parameters stored, and parameters used for one
        token. Both include the router (gate) weights, emb_dim * num_experts.

    Hint: one SwiGLU expert has 3 * emb_dim * hidden_dim parameters.
    """
    raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import importlib.util
from pathlib import Path
import pytest


def test_param_counts():
    total, active = moe_param_counts(8, 16, num_experts=4, num_experts_per_tok=2)
    assert (total, active) == (4 * 384 + 32, 2 * 384 + 32)
    # A dense SwiGLU layer is the num_experts=1, k=1 special case plus a tiny router.
    assert moe_param_counts(2048, 8192, 1, 1) == (3 * 2048 * 8192 + 2048,) * 2
