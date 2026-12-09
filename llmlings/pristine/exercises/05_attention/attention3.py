"""Attention 3: causal attention with dropout

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch03/01_main-chapter-code/ch03.ipynb (sections 3.3 to 3.6) and https://github.com/rasbt/LLMs-from-scratch/blob/main/ch03/01_main-chapter-code/multihead-attention.ipynb.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/05_attention/attention3.py`.
"""


import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# TODO: causal attention with dropout
# ---------------------------------------------------------------------------


class CausalAttention(nn.Module):
    """Batched self-attention where each token only attends to itself and the past.

    Required attribute names:
        self.W_query, self.W_key, self.W_value: nn.Linear(d_in, d_out, bias=qkv_bias)
        self.dropout: nn.Dropout(dropout)
        self.mask: a registered buffer (register_buffer("mask", ...)) holding
            torch.triu(torch.ones(context_length, context_length), diagonal=1)

    forward(x) takes x of shape (batch, num_tokens, d_in) and returns
    (batch, num_tokens, d_out). num_tokens may be smaller than context_length.

    Hint: fill the masked positions of the scores with -torch.inf (masked_fill_
    with self.mask.bool()[:num_tokens, :num_tokens]), then scale, softmax, and
    apply dropout to the attention weights. Use keys.transpose(1, 2) now that
    there is a batch dimension.
    """

    def __init__(self, d_in: int, d_out: int, context_length: int, dropout: float, qkv_bias: bool = False) -> None:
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


def test_mask_buffer():
    ca = CausalAttention(3, 2, context_length=6, dropout=0.0)
    assert "mask" in dict(ca.named_buffers())
    assert torch.equal(ca.mask, torch.triu(torch.ones(6, 6), diagonal=1))


def test_matches_reference():
    torch.manual_seed(123)
    ref = ch03.CausalAttention(3, 2, 6, 0.0)
    ca = CausalAttention(3, 2, 6, 0.0)
    ca.load_state_dict(ref.state_dict())
    batch = torch.stack((INPUTS, INPUTS.flip(0)))
    assert torch.allclose(ca(batch), ref(batch), atol=1e-6)
    # Fewer tokens than context_length
    assert torch.allclose(ca(batch[:, :4]), ref(batch[:, :4]), atol=1e-6)


def test_is_causal():
    torch.manual_seed(0)
    ca = CausalAttention(4, 4, 8, 0.0)
    x = torch.randn(1, 8, 4)
    x2 = x.clone()
    x2[0, 5:] = torch.randn(3, 4)
    out, out2 = ca(x), ca(x2)
    assert torch.allclose(out[0, :5], out2[0, :5], atol=1e-6)
    assert not torch.allclose(out[0, 5:], out2[0, 5:])


def test_dropout_only_in_train_mode():
    torch.manual_seed(0)
    ca = CausalAttention(4, 4, 8, dropout=0.5)
    x = torch.randn(2, 8, 4)
    ca.eval()
    assert torch.allclose(ca(x), ca(x))
    ca.train()
    assert not torch.allclose(ca(x), ca(x))
