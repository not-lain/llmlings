"""LoRA 1: the low-rank update

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/appendix-E/01_main-chapter-code/appendix-E.ipynb (sections E.1 and E.4).

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/13_lora/lora1.py`.
"""


import math
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# TODO: the low-rank update
# ---------------------------------------------------------------------------


class LoRALayer(nn.Module):
    """Compute (alpha / rank) * (x @ A @ B).

    Required attribute names:
        self.A: nn.Parameter of shape (in_dim, rank), initialized with
            torch.nn.init.kaiming_uniform_(self.A, a=math.sqrt(5)).
        self.B: nn.Parameter of shape (rank, out_dim), initialized to zeros.
        self.alpha, self.rank: the hyperparameters.

    Create A before B so the random init matches the book.

    Hint: B starts at zero, so the update is zero at the beginning of
    training and the wrapped model behaves exactly like the original.
    """

    def __init__(self, in_dim: int, out_dim: int, rank: int, alpha: float) -> None:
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


def test_init_matches_reference():
    torch.manual_seed(0)
    lora = LoRALayer(10, 6, rank=3, alpha=4)
    torch.manual_seed(0)
    ref = appendix_e.LoRALayer(10, 6, rank=3, alpha=4)
    assert isinstance(lora.A, torch.nn.Parameter) and isinstance(lora.B, torch.nn.Parameter)
    assert lora.A.shape == (10, 3) and lora.B.shape == (3, 6)
    assert torch.equal(lora.A, ref.A)
    assert torch.count_nonzero(lora.B) == 0
    assert lora.alpha == 4 and lora.rank == 3


def test_forward_matches_reference():
    lora = LoRALayer(10, 6, rank=3, alpha=4)
    ref = appendix_e.LoRALayer(10, 6, rank=3, alpha=4)
    torch.manual_seed(1)
    with torch.no_grad():
        ref.B.normal_()
    lora.load_state_dict(ref.state_dict())
    x = torch.randn(2, 5, 10)
    out = lora(x)
    assert out.shape == (2, 5, 6)
    assert torch.allclose(out, ref(x))
    assert torch.allclose(out, (4 / 3) * (x @ ref.A @ ref.B), atol=1e-6)
