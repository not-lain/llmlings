"""Attention 4: multi-head attention with weight splits

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch03/01_main-chapter-code/ch03.ipynb (sections 3.3 to 3.6) and https://github.com/rasbt/LLMs-from-scratch/blob/main/ch03/01_main-chapter-code/multihead-attention.ipynb.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/05_attention/attention4.py`.
"""


import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# TODO: multi-head attention with weight splits
# ---------------------------------------------------------------------------


class MultiHeadAttention(nn.Module):
    """Causal multi-head attention computed with one set of projections.

    Required attribute names:
        self.d_out, self.num_heads, self.head_dim (= d_out // num_heads)
        self.W_query, self.W_key, self.W_value: nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj: nn.Linear(d_out, d_out)
        self.dropout: nn.Dropout(dropout)
        self.mask: registered buffer, same as in CausalAttention

    Use a plain `assert` so that a d_out not divisible by num_heads raises
    AssertionError.

    forward(x) takes (batch, num_tokens, d_in) and returns (batch, num_tokens, d_out).

    Hint: project, then .view(b, num_tokens, num_heads, head_dim) and
    .transpose(1, 2) so heads become a batch-like dimension. After attention,
    transpose back, .reshape(b, num_tokens, d_out) and apply out_proj.
    """

    def __init__(self, d_in: int, d_out: int, context_length: int, dropout: float, num_heads: int, qkv_bias: bool = False) -> None:
        super().__init__()
        raise NotImplementedError("TODO")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import pytest
from llms_from_scratch import ch03


def test_attributes():
    mha = MultiHeadAttention(6, 8, context_length=5, dropout=0.0, num_heads=4)
    assert mha.head_dim == 2 and mha.num_heads == 4 and mha.d_out == 8
    assert mha.out_proj.weight.shape == (8, 8)
    assert torch.equal(mha.mask, torch.triu(torch.ones(5, 5), diagonal=1))
    with pytest.raises(AssertionError):
        MultiHeadAttention(6, 9, 5, 0.0, num_heads=4)


@pytest.mark.parametrize("num_heads,qkv_bias", [(1, False), (2, True), (4, False)])
def test_matches_reference(num_heads, qkv_bias):
    torch.manual_seed(123)
    ref = ch03.MultiHeadAttention(6, 8, 7, 0.0, num_heads, qkv_bias)
    mha = MultiHeadAttention(6, 8, 7, 0.0, num_heads, qkv_bias)
    mha.load_state_dict(ref.state_dict())
    x = torch.randn(3, 7, 6)
    assert torch.allclose(mha(x), ref(x), atol=1e-6)
    assert torch.allclose(mha(x[:, :3]), ref(x[:, :3]), atol=1e-6)


def test_is_causal():
    torch.manual_seed(0)
    mha = MultiHeadAttention(4, 8, 6, 0.0, num_heads=2)
    x = torch.randn(2, 6, 4)
    x2 = x.clone()
    x2[:, -1] += 1.0
    out, out2 = mha(x), mha(x2)
    assert torch.allclose(out[:, :-1], out2[:, :-1], atol=1e-6)
    assert not torch.allclose(out[:, -1], out2[:, -1])
