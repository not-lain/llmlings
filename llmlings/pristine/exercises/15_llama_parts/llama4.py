"""Llama parts 4: rotary position embeddings (RoPE)

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/07_gpt_to_llama/README.md, https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/07_gpt_to_llama/converting-gpt-to-llama2.ipynb (sections 1.1 to 1.4) and converting-llama2-to-llama3.ipynb (section on RoPE). The finished code lives in https://github.com/rasbt/LLMs-from-scratch/blob/main/pkg/llms_from_scratch/llama3.py.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/15_llama_parts/llama4.py`.
"""


import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# TODO: rotary position embeddings (RoPE)
# ---------------------------------------------------------------------------


def compute_rope_params(head_dim: int, theta_base: float = 10_000, context_length: int = 4096) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute the RoPE cosine and sine tables.

    Args:
        head_dim: even int, the per-head dimension.
        theta_base: the base of the inverse frequencies.
        context_length: number of positions to precompute.

    Returns:
        (cos, sin), each a float32 tensor of shape (context_length, head_dim).

    Hint: inv_freq[i] = 1 / theta_base ** (2i / head_dim) for
    i = 0 ... head_dim/2 - 1. angles = positions[:, None] * inv_freq[None, :]
    has shape (context_length, head_dim // 2). Duplicate it with
    torch.cat([angles, angles], dim=1) to match the split-halves layout that
    apply_rope uses.
    """
    raise NotImplementedError("TODO")


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate `x` by its position, split-halves style (as in llama3.py).

    Args:
        x: tensor of shape (batch, num_heads, seq_len, head_dim). Token t of
            the sequence is at position t.
        cos, sin: tables from compute_rope_params, with at least seq_len rows.

    Returns:
        A tensor with the same shape and dtype as x.

    Hint: with x1 = first half and x2 = second half of the last dim,
    rotated = cat(-x2, x1) and the result is x * cos + rotated * sin. Slice the
    tables to seq_len rows and add two leading singleton dims to broadcast.
    """
    raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import pytest


def test_matches_llama3_rope():
    from llms_from_scratch.llama3 import apply_rope as ref_apply_rope, compute_rope_params as ref_compute_rope_params

    cos, sin = compute_rope_params(head_dim=16, theta_base=500_000, context_length=32)
    ref_cos, ref_sin = ref_compute_rope_params(head_dim=16, theta_base=500_000, context_length=32)
    assert cos.shape == (32, 16)
    assert torch.allclose(cos, ref_cos, atol=1e-6)
    assert torch.allclose(sin, ref_sin, atol=1e-6)

    torch.manual_seed(0)
    x = torch.randn(2, 3, 10, 16)
    assert torch.allclose(apply_rope(x, cos, sin), ref_apply_rope(x, ref_cos, ref_sin), atol=1e-6)


def test_position_zero_is_identity():
    cos, sin = compute_rope_params(head_dim=8, context_length=4)
    x = torch.randn(1, 1, 1, 8)
    assert torch.allclose(apply_rope(x, cos, sin), x)


def test_preserves_norms():
    cos, sin = compute_rope_params(head_dim=32, context_length=64)
    x = torch.randn(2, 4, 64, 32)
    out = apply_rope(x, cos, sin)
    assert torch.allclose(out.norm(dim=-1), x.norm(dim=-1), atol=1e-4)


def test_dot_product_depends_on_relative_position():
    torch.manual_seed(0)
    seq_len, head_dim = 20, 16
    cos, sin = compute_rope_params(head_dim=head_dim, context_length=seq_len)
    # The same query and key vector at every position.
    q = apply_rope(torch.randn(head_dim).expand(1, 1, seq_len, head_dim), cos, sin)[0, 0]
    k = apply_rope(torch.randn(head_dim).expand(1, 1, seq_len, head_dim), cos, sin)[0, 0]
    scores = q @ k.T  # scores[m, n] = q_m . k_n

    for offset in (0, 1, 5):
        diag = torch.diagonal(scores, offset=-offset)  # m - n == offset
        assert torch.allclose(diag, diag[0].expand_as(diag), atol=1e-4)
    # And it does depend on the offset.
    assert not torch.isclose(scores[3, 3], scores[4, 3], atol=1e-3)
