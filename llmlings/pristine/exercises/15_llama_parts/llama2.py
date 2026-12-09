"""Llama parts 2: SiLU

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/07_gpt_to_llama/README.md, https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/07_gpt_to_llama/converting-gpt-to-llama2.ipynb (sections 1.1 to 1.4) and converting-llama2-to-llama3.ipynb (section on RoPE). The finished code lives in https://github.com/rasbt/LLMs-from-scratch/blob/main/pkg/llms_from_scratch/llama3.py.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/15_llama_parts/llama2.py`.
"""


import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# TODO: SiLU
# ---------------------------------------------------------------------------


class SiLU(nn.Module):
    """SiLU (also called swish): x * sigmoid(x).

    Hint: do not call torch.nn.functional.silu here, the tests compare
    against it.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import pytest


def test_silu():
    x = torch.linspace(-6, 6, 101)
    assert torch.allclose(SiLU()(x), torch.nn.functional.silu(x), atol=1e-6)
