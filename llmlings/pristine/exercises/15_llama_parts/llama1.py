"""Llama parts 1: RMSNorm

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/07_gpt_to_llama/README.md, https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/07_gpt_to_llama/converting-gpt-to-llama2.ipynb (sections 1.1 to 1.4) and converting-llama2-to-llama3.ipynb (section on RoPE). The finished code lives in https://github.com/rasbt/LLMs-from-scratch/blob/main/pkg/llms_from_scratch/llama3.py.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/15_llama_parts/llama1.py`.
"""


import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# TODO: RMSNorm
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    """Root mean square normalization (no mean subtraction, no shift).

    Required attribute names (the tests copy weights from torch.nn.RMSNorm):
        self.eps: float
        self.weight: nn.Parameter of shape (emb_dim,), initialized to ones

    forward(x) returns x / sqrt(mean(x**2 over the last dim) + eps) * weight,
    with the same shape and dtype as x.

    Hint: torch.rsqrt is 1 / sqrt. Compute in float32 and cast back with
    .to(x.dtype) so bfloat16 inputs stay accurate.
    """

    def __init__(self, emb_dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        raise NotImplementedError("TODO")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import pytest


def test_matches_torch_rmsnorm():
    torch.manual_seed(0)
    ref = torch.nn.RMSNorm(8, eps=1e-5)
    with torch.no_grad():
        ref.weight.copy_(torch.randn(8))
    norm = RMSNorm(8)
    assert torch.allclose(norm.weight, torch.ones(8))
    norm.load_state_dict(ref.state_dict())

    x = torch.randn(2, 3, 8) * 5
    assert torch.allclose(norm(x), ref(x), atol=1e-6)


def test_unit_rms_and_bfloat16():
    norm = RMSNorm(16)
    x = torch.randn(4, 16) * 10 + 3
    out = norm(x)
    assert torch.allclose(out.pow(2).mean(dim=-1), torch.ones(4), atol=1e-4)
    out_bf16 = norm.to(torch.bfloat16)(x.to(torch.bfloat16))
    assert out_bf16.dtype == torch.bfloat16
