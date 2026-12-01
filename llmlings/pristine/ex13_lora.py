"""Exercise 13: parameter-efficient finetuning with LoRA.

Read first: LLMs-from-scratch/appendix-E/01_main-chapter-code/appendix-E.ipynb
(sections E.1 and E.4).

Run the tests: uv run pytest tests/test_ex13_lora.py
"""

import math

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Task 1: the low-rank update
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

    def __init__(self, in_dim, out_dim, rank, alpha):
        super().__init__()
        raise NotImplementedError("TODO: Task 1")

    def forward(self, x):
        raise NotImplementedError("TODO: Task 1")


# ---------------------------------------------------------------------------
# Task 2: wrap a Linear layer
# ---------------------------------------------------------------------------
class LinearWithLoRA(nn.Module):
    """Return linear(x) + lora(x).

    Required attribute names:
        self.linear: the original nn.Linear (keep the same object).
        self.lora: LoRALayer(linear.in_features, linear.out_features, rank, alpha).
    """

    def __init__(self, linear, rank, alpha):
        super().__init__()
        raise NotImplementedError("TODO: Task 2")

    def forward(self, x):
        raise NotImplementedError("TODO: Task 2")


# ---------------------------------------------------------------------------
# Task 3: replace every Linear layer, recursively
# ---------------------------------------------------------------------------
def replace_linear_with_lora(model, rank, alpha):
    """Replace every nn.Linear inside `model` with LinearWithLoRA, in place.

    Args:
        model: any nn.Module (e.g. llms_from_scratch.ch04.GPTModel).
        rank, alpha: LoRA hyperparameters.

    Returns:
        None.

    Hint: loop over model.named_children(). Replace Linear children with
    setattr(model, name, ...) and recurse into everything else. Visit children
    in that order so the random A inits match the book.
    """
    raise NotImplementedError("TODO: Task 3")


# ---------------------------------------------------------------------------
# Task 4: freeze the base model and count what is left to train
# ---------------------------------------------------------------------------
def count_trainable_params(model):
    """Return the number of parameter elements with requires_grad=True."""
    raise NotImplementedError("TODO: Task 4")


def add_lora(model, rank, alpha):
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
    raise NotImplementedError("TODO: Task 4")
