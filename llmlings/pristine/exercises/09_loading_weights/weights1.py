"""Loading weights 1: a shape-checked assignment

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/01_main-chapter-code/ch05.ipynb (section 5.5).

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/09_loading_weights/weights1.py`.
"""


import numpy as np
import torch


# ---------------------------------------------------------------------------
# TODO: a shape-checked assignment
# ---------------------------------------------------------------------------


def assign(left: torch.Tensor, right: np.ndarray) -> torch.nn.Parameter:
    """Return `right` as a new torch.nn.Parameter, after checking its shape.

    Args:
        left: the existing parameter (only its shape is used).
        right: numpy array (or tensor) with the new values.

    Returns:
        torch.nn.Parameter holding a float copy of `right`.

    Raises:
        ValueError if left.shape != right.shape.
    """
    raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import pytest
from llms_from_scratch import ch05
from llms_from_scratch.ch04 import GPTModel


def test_assign_returns_parameter():
    left = torch.nn.Parameter(torch.zeros(2, 3))
    right = np.arange(6, dtype=np.float32).reshape(2, 3)
    out = assign(left, right)
    assert isinstance(out, torch.nn.Parameter) and out.requires_grad
    assert torch.equal(out.data, torch.tensor(right))


def test_assign_checks_shape():
    left = torch.nn.Parameter(torch.zeros(2, 3))
    with pytest.raises(ValueError):
        assign(left, np.zeros((3, 2), dtype=np.float32))
