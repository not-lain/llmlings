"""Attention 2: self-attention with trainable weights

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch03/01_main-chapter-code/ch03.ipynb (sections 3.3 to 3.6) and https://github.com/rasbt/LLMs-from-scratch/blob/main/ch03/01_main-chapter-code/multihead-attention.ipynb.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/05_attention/attention2.py`.
"""


import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# TODO: self-attention with trainable weights
# ---------------------------------------------------------------------------


class SelfAttention_v2(nn.Module):
    """Scaled dot-product self-attention for a single (unbatched) sequence.

    Required attribute names (the tests copy weights by name):
        self.W_query, self.W_key, self.W_value: nn.Linear(d_in, d_out, bias=qkv_bias)

    forward(x) takes x of shape (num_tokens, d_in) and returns (num_tokens, d_out).

    Hint: divide the scores by sqrt(d_k), where d_k = keys.shape[-1], before
    the softmax.
    """

    def __init__(self, d_in: int, d_out: int, qkv_bias: bool = False) -> None:
        super().__init__()
        raise NotImplementedError("TODO")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import pytest
from llms_from_scratch import ch03


# The "Your journey starts with one step" embeddings from section 3.3
INPUTS = torch.tensor(
    [[0.43, 0.15, 0.89],
     [0.55, 0.87, 0.66],
     [0.57, 0.85, 0.64],
     [0.22, 0.58, 0.33],
     [0.77, 0.25, 0.10],
     [0.05, 0.80, 0.55]]
)


def test_matches_reference():
    torch.manual_seed(123)
    ref = ch03.SelfAttention_v2(3, 2)
    sa = SelfAttention_v2(3, 2)
    sa.load_state_dict(ref.state_dict())
    assert torch.allclose(sa(INPUTS), ref(INPUTS), atol=1e-6)


def test_qkv_bias():
    assert SelfAttention_v2(3, 2, qkv_bias=True).W_query.bias is not None
    assert SelfAttention_v2(3, 2).W_query.bias is None
