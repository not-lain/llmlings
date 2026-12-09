"""LoRA 2: wrap a Linear layer

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/appendix-E/01_main-chapter-code/appendix-E.ipynb (sections E.1 and E.4).

The code under "Given" comes from the earlier exercises in this topic, already
solved, so this file works on its own.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/13_lora/lora2.py`.
"""


import math
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Given: solved in earlier exercises
# ---------------------------------------------------------------------------


class LoRALayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, rank: int, alpha: float) -> None:
        super().__init__()
        self.A = nn.Parameter(torch.empty(in_dim, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(rank, out_dim))
        self.alpha = alpha
        self.rank = rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.alpha / self.rank) * (x @ self.A @ self.B)


# ---------------------------------------------------------------------------
# TODO: wrap a Linear layer
# ---------------------------------------------------------------------------


class LinearWithLoRA(nn.Module):
    """Return linear(x) + lora(x).

    Required attribute names:
        self.linear: the original nn.Linear (keep the same object).
        self.lora: LoRALayer(linear.in_features, linear.out_features, rank, alpha).
    """

    def __init__(self, linear: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        raise NotImplementedError("TODO")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import copy
import pytest
from llms_from_scratch import appendix_e
from llms_from_scratch.ch04 import GPTModel


def test_equals_base_when_b_is_zero():
    torch.manual_seed(0)
    linear = torch.nn.Linear(7, 5)
    wrapped = LinearWithLoRA(linear, rank=2, alpha=8)
    assert wrapped.linear is linear
    assert isinstance(wrapped.lora, LoRALayer)
    x = torch.randn(3, 7)
    assert torch.allclose(wrapped(x), linear(x))


def test_matches_reference():
    torch.manual_seed(0)
    linear = torch.nn.Linear(7, 5)
    ref = appendix_e.LinearWithLoRA(copy.deepcopy(linear), rank=2, alpha=8)
    with torch.no_grad():
        ref.lora.B.normal_()
    wrapped = LinearWithLoRA(linear, rank=2, alpha=8)
    wrapped.load_state_dict(ref.state_dict())
    x = torch.randn(3, 7)
    assert not torch.allclose(wrapped(x), linear(x))
    assert torch.allclose(wrapped(x), ref(x))
