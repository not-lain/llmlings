"""Intro 2: a PyTorch warm-up

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/appendix-A/01_main-chapter-code/code-part1.ipynb (sections A.2 to A.4).

This course builds everything with PyTorch tensors. These three small tasks
cover the moves you will use all the time: changing a tensor's shape,
multiplying matrices, and asking autograd for a gradient.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/00_intro/intro2.py`.
"""


import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# TODO: reshape and transpose
# ---------------------------------------------------------------------------


def reshape_and_transpose(x: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """Reshape `x` into a (rows, cols) matrix, then return its transpose.

    x is any tensor with rows * cols elements, for example torch.arange(6).
    The result has shape (cols, rows).

    Example: reshape_and_transpose(torch.arange(6), 2, 3) gives
        tensor([[0, 3],
                [1, 4],
                [2, 5]])

    Hint: tensors have a .reshape(...) method and a .T property.
    """
    raise NotImplementedError("TODO")


# ---------------------------------------------------------------------------
# TODO: a linear layer by hand
# ---------------------------------------------------------------------------


def linear_forward(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """Compute what nn.Linear does: x times the transposed weight, plus bias.

    Shapes:
        x:      (batch, in_features)
        weight: (out_features, in_features)   (the same layout nn.Linear uses)
        bias:   (out_features,)
        result: (batch, out_features)

    Hint: `@` is matrix multiplication. The weight has to be transposed so the
    inner dimensions line up. The bias is added to every row by broadcasting.
    """
    raise NotImplementedError("TODO")


# ---------------------------------------------------------------------------
# TODO: one autograd step
# ---------------------------------------------------------------------------


def logistic_loss_grads(x1: float, w1: float, b: float, y: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The tiny logistic regression from section A.4, with its gradients.

    x1, w1, b and y are plain Python floats. Compute:
        z = x1 * w1 + b
        a = sigmoid(z)
        loss = binary cross entropy between a and y

    Return a tuple (loss, grad_w1, grad_b) of 0-dim tensors, where grad_w1 and
    grad_b are d(loss)/d(w1) and d(loss)/d(b).

    Hint: turn w1 and b into tensors with requires_grad=True. Use torch.sigmoid
    and F.binary_cross_entropy (y must be a tensor too), call loss.backward(),
    then read w1.grad and b.grad. torch.autograd.grad works as well.
    """
    raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import pytest


def test_reshape_and_transpose_example():
    out = reshape_and_transpose(torch.arange(6), 2, 3)
    assert out.shape == (3, 2)
    assert torch.equal(out, torch.tensor([[0, 3], [1, 4], [2, 5]]))


def test_reshape_and_transpose_other_shape():
    x = torch.arange(12.0)
    out = reshape_and_transpose(x, 3, 4)
    assert out.shape == (4, 3)
    assert torch.equal(out, x.view(3, 4).t())


def test_linear_forward_shape():
    x = torch.randn(5, 3)
    out = linear_forward(x, torch.randn(2, 3), torch.randn(2))
    assert out.shape == (5, 2)


def test_linear_forward_matches_nn_linear():
    torch.manual_seed(123)
    layer = torch.nn.Linear(4, 3)
    x = torch.randn(2, 4)
    with torch.no_grad():
        assert torch.allclose(linear_forward(x, layer.weight, layer.bias), layer(x), atol=1e-6)


def test_logistic_loss_matches_book():
    # Section A.4 uses y = 1.0, x1 = 1.1, w1 = 2.2, b = 0.0
    loss, grad_w1, grad_b = logistic_loss_grads(1.1, 2.2, 0.0, 1.0)
    assert torch.isclose(loss.detach(), torch.tensor(0.0852), atol=1e-4)
    assert torch.isclose(grad_w1, torch.tensor(-0.0898), atol=1e-4)
    assert torch.isclose(grad_b, torch.tensor(-0.0817), atol=1e-4)


def test_logistic_grads_match_formula():
    # For sigmoid + binary cross entropy, d(loss)/dz = a - y
    x1, w1, b, y = -0.7, 0.4, 0.3, 0.0
    a = torch.sigmoid(torch.tensor(x1 * w1 + b))
    _, grad_w1, grad_b = logistic_loss_grads(x1, w1, b, y)
    assert torch.isclose(grad_b, a - y, atol=1e-6)
    assert torch.isclose(grad_w1, (a - y) * x1, atol=1e-6)
