"""GPT model 2: feed forward network and transformer block

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/01_main-chapter-code/ch04.ipynb (sections 4.1 to 4.7).

The code under "Given" comes from the earlier exercises in this topic, already
solved, so this file works on its own.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/06_gpt_model/gpt2.py`.
"""


from typing import Any

import torch
import torch.nn as nn
from llms_from_scratch.ch03 import MultiHeadAttention


# ---------------------------------------------------------------------------
# Given: solved in earlier exercises
# ---------------------------------------------------------------------------


class LayerNorm(nn.Module):
    def __init__(self, emb_dim: int) -> None:
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        return self.scale * (x - mean) / torch.sqrt(var + self.eps) + self.shift


class GELU(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 0.5 * x * (1 + torch.tanh(
            (2.0 / torch.pi) ** 0.5 * (x + 0.044715 * torch.pow(x, 3))
        ))


# ---------------------------------------------------------------------------
# TODO: feed forward network and transformer block
# ---------------------------------------------------------------------------


class FeedForward(nn.Module):
    """Linear(emb_dim, 4*emb_dim) -> GELU -> Linear(4*emb_dim, emb_dim).

    Required attribute names:
        self.layers: nn.Sequential with exactly those three modules, in order
            (so the state dict keys are layers.0.* and layers.2.*).
    """

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        raise NotImplementedError("TODO")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO")


class TransformerBlock(nn.Module):
    """A pre-norm transformer block with two shortcut connections.

    Required attribute names:
        self.att: MultiHeadAttention(d_in=emb_dim, d_out=emb_dim,
            context_length=..., num_heads=n_heads, dropout=drop_rate,
            qkv_bias=qkv_bias) (already imported above)
        self.ff: FeedForward(cfg)
        self.norm1, self.norm2: LayerNorm(emb_dim)
        self.drop_shortcut: nn.Dropout(drop_rate)

    forward(x):
        x = x + drop_shortcut(att(norm1(x)))
        x = x + drop_shortcut(ff(norm2(x)))

    Hint: the norm comes before each sub-layer ("pre-norm"); the shortcut adds
    the input that went into the norm.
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
from llms_from_scratch import ch04


TINY = {"vocab_size": 60, "context_length": 8, "emb_dim": 16, "n_heads": 4,
        "n_layers": 2, "drop_rate": 0.0, "qkv_bias": False}


def test_feedforward_matches_reference():
    torch.manual_seed(0)
    ref = ch04.FeedForward(TINY)
    ff = FeedForward(TINY)
    ff.load_state_dict(ref.state_dict())
    x = torch.randn(2, 5, 16)
    assert torch.allclose(ff(x), ref(x), atol=1e-6)


def test_block_matches_reference():
    torch.manual_seed(0)
    ref = ch04.TransformerBlock(TINY)
    for p in ref.parameters():
        p.data = torch.randn_like(p) * 0.3
    block = TransformerBlock(TINY)
    block.load_state_dict(ref.state_dict())
    x = torch.randn(2, 6, 16)
    assert torch.allclose(block(x), ref(x), atol=1e-5)


def test_block_has_shortcuts():
    block = TransformerBlock(TINY)
    for p in block.parameters():
        torch.nn.init.zeros_(p)
    x = torch.randn(2, 6, 16)
    # With all-zero weights both sub-layers output zero, so only the shortcut remains
    assert torch.allclose(block(x), x)
