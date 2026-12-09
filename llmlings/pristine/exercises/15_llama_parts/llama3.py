"""Llama parts 3: SwiGLU feed-forward

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/07_gpt_to_llama/README.md, https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/07_gpt_to_llama/converting-gpt-to-llama2.ipynb (sections 1.1 to 1.4) and converting-llama2-to-llama3.ipynb (section on RoPE). The finished code lives in https://github.com/rasbt/LLMs-from-scratch/blob/main/pkg/llms_from_scratch/llama3.py.

The code under "Given" comes from the earlier exercises in this topic, already
solved, so this file works on its own.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/15_llama_parts/llama3.py`.
"""


from typing import Any

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Given: solved in earlier exercises
# ---------------------------------------------------------------------------


class SiLU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(x)


# ---------------------------------------------------------------------------
# TODO: SwiGLU feed-forward
# ---------------------------------------------------------------------------


class FeedForward(nn.Module):
    """Llama's gated feed-forward module.

    Args (in cfg): "emb_dim", "hidden_dim", and optionally "dtype".

    Required attribute names (the tests copy weights from llama3.FeedForward):
        self.fc1: nn.Linear(emb_dim, hidden_dim, bias=False)  (gate)
        self.fc2: nn.Linear(emb_dim, hidden_dim, bias=False)  (up)
        self.fc3: nn.Linear(hidden_dim, emb_dim, bias=False)  (down)
        self.silu: SiLU() from Task 2

    forward(x) returns fc3(silu(fc1(x)) * fc2(x)).

    Hint: cfg.get("dtype") lets the dtype key be optional; nn.Linear accepts
    dtype=None.
    """

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        raise NotImplementedError("TODO")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import pytest


def test_matches_llama3_feedforward():
    from llms_from_scratch.llama3 import FeedForward as RefFF

    cfg = {"emb_dim": 8, "hidden_dim": 20, "dtype": torch.float32}
    torch.manual_seed(0)
    ref = RefFF(cfg)
    ff = FeedForward(cfg)
    ff.load_state_dict(ref.state_dict())

    x = torch.randn(2, 5, 8)
    assert torch.allclose(ff(x), ref(x), atol=1e-6)
