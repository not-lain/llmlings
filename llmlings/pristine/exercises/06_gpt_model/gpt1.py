"""GPT model 1: layer normalization and GELU

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/01_main-chapter-code/ch04.ipynb (sections 4.1 to 4.7).

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/06_gpt_model/gpt1.py`.
"""


import torch
import torch.nn as nn
from llms_from_scratch.ch03 import MultiHeadAttention


# ---------------------------------------------------------------------------
# TODO: layer normalization and GELU
# ---------------------------------------------------------------------------


class LayerNorm(nn.Module):
    """Normalize the last dimension to zero mean and unit variance.

    Required attribute names (the tests copy weights by name):
        self.eps = 1e-5
        self.scale: nn.Parameter of ones, shape (emb_dim,)
        self.shift: nn.Parameter of zeros, shape (emb_dim,)

    Hint: use the biased variance (unbiased=False), add eps inside the sqrt,
    and return scale * norm_x + shift.
    """

    def __init__(self, emb_dim: int) -> None:
        super().__init__()
        raise NotImplementedError("TODO")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO")


class GELU(nn.Module):
    """The tanh approximation of GELU used by GPT-2.

    GELU(x) = 0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))

    Hint: torch.tanh, torch.pow, and torch.pi are all you need.
    """

    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import pytest
from llms_from_scratch import ch04


def test_layernorm_matches_reference():
    torch.manual_seed(0)
    ref = ch04.LayerNorm(5)
    ref.scale.data = torch.randn(5)
    ref.shift.data = torch.randn(5)
    ln = LayerNorm(5)
    assert ln.eps == 1e-5
    ln.load_state_dict(ref.state_dict())
    x = torch.randn(3, 4, 5) * 3 + 2
    assert torch.allclose(ln(x), ref(x), atol=1e-6)


def test_layernorm_normalizes():
    torch.manual_seed(0)
    out = LayerNorm(6)(torch.randn(4, 6) * 5 + 3)
    assert torch.allclose(out.mean(dim=-1), torch.zeros(4), atol=1e-5)
    assert torch.allclose(out.var(dim=-1, unbiased=False), torch.ones(4), atol=1e-3)


def test_gelu():
    x = torch.linspace(-5, 5, 101)
    out = GELU()(x)
    assert torch.allclose(out, ch04.GELU()(x), atol=1e-6)
    assert torch.allclose(out, torch.nn.functional.gelu(x, approximate="tanh"), atol=1e-6)
