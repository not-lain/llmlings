"""LoRA 4: freeze the base model and count what is left to train

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/appendix-E/01_main-chapter-code/appendix-E.ipynb (sections E.1 and E.4).

The code under "Given" comes from the earlier exercises in this topic, already
solved, so this file works on its own.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/13_lora/lora4.py`.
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


class LinearWithLoRA(nn.Module):
    def __init__(self, linear: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        self.linear = linear
        self.lora = LoRALayer(linear.in_features, linear.out_features, rank, alpha)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x) + self.lora(x)


def replace_linear_with_lora(model: nn.Module, rank: int, alpha: float) -> None:
    for name, module in model.named_children():
        if isinstance(module, nn.Linear):
            setattr(model, name, LinearWithLoRA(module, rank, alpha))
        else:
            replace_linear_with_lora(module, rank, alpha)


# ---------------------------------------------------------------------------
# TODO: freeze the base model and count what is left to train
# ---------------------------------------------------------------------------


def count_trainable_params(model: nn.Module) -> int:
    """Return the number of parameter elements with requires_grad=True."""
    raise NotImplementedError("TODO")


def add_lora(model: nn.Module, rank: int, alpha: float) -> nn.Module:
    """Freeze all existing parameters of `model`, then add LoRA adapters.

    After this, only the LoRA A and B matrices are trainable.

    Args:
        model: nn.Module.
        rank, alpha: LoRA hyperparameters.

    Returns:
        The same model object.

    Hint: freeze first, then call replace_linear_with_lora. New parameters
    are trainable by default.
    """
    raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import copy
import pytest
from llms_from_scratch import appendix_e
from llms_from_scratch.ch04 import GPTModel


CFG = {"vocab_size": 60, "context_length": 8, "emb_dim": 12, "n_heads": 3,
       "n_layers": 2, "drop_rate": 0.0, "qkv_bias": True}


def make_gpt(seed: int = 0) -> GPTModel:
    torch.manual_seed(seed)
    return GPTModel(CFG).eval()


def test_count_trainable_params():
    lin = torch.nn.Linear(4, 3)
    assert count_trainable_params(lin) == 15
    lin.bias.requires_grad = False
    assert count_trainable_params(lin) == 12


def test_only_lora_trainable():
    model = make_gpt()
    total_before = sum(p.numel() for p in model.parameters())
    rank = 2
    expected = sum(rank * (m.in_features + m.out_features)
                   for m in model.modules() if isinstance(m, torch.nn.Linear))

    out = add_lora(model, rank=rank, alpha=4)
    assert out is model
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable, "LoRA parameters must be trainable"
    assert all(n.endswith(".lora.A") or n.endswith(".lora.B") for n in trainable)
    assert count_trainable_params(model) == expected
    total_after = sum(p.numel() for p in model.parameters())
    assert total_after == total_before + expected

    x = torch.randint(0, CFG["vocab_size"], (2, 6))
    model(x).sum().backward()
    assert model.tok_emb.weight.grad is None
    assert model.out_head.lora.A.grad is not None
