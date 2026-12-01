"""Exercise 05: attention mechanisms.

Read first: LLMs-from-scratch/ch03/01_main-chapter-code/ch03.ipynb (sections 3.3 to 3.6)
and ch03/01_main-chapter-code/multihead-attention.ipynb.

Run the tests: uv run pytest tests/test_ex05_attention.py
"""

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Task 1: simplified self-attention without trainable weights
# ---------------------------------------------------------------------------
def simple_attention(inputs):
    """Compute attention scores, weights and context vectors for every token.

    Args:
        inputs: FloatTensor of shape (num_tokens, d), one embedding per row.

    Returns:
        A tuple (attn_scores, attn_weights, context_vecs):
            attn_scores: (num_tokens, num_tokens), dot product of every pair of rows.
            attn_weights: (num_tokens, num_tokens), softmax of each score row.
            context_vecs: (num_tokens, d), attention-weighted sums of the inputs.

    Hint: each of the three is one line of matrix math. There is no scaling here.
    """
    raise NotImplementedError("TODO: Task 1")


# ---------------------------------------------------------------------------
# Task 2: self-attention with trainable weights
# ---------------------------------------------------------------------------
class SelfAttention_v2(nn.Module):
    """Scaled dot-product self-attention for a single (unbatched) sequence.

    Required attribute names (the tests copy weights by name):
        self.W_query, self.W_key, self.W_value: nn.Linear(d_in, d_out, bias=qkv_bias)

    forward(x) takes x of shape (num_tokens, d_in) and returns (num_tokens, d_out).

    Hint: divide the scores by sqrt(d_k), where d_k = keys.shape[-1], before
    the softmax.
    """

    def __init__(self, d_in, d_out, qkv_bias=False):
        super().__init__()
        raise NotImplementedError("TODO: Task 2")

    def forward(self, x):
        raise NotImplementedError("TODO: Task 2")


# ---------------------------------------------------------------------------
# Task 3: causal attention with dropout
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

    def __init__(self, d_in, d_out, context_length, dropout, qkv_bias=False):
        super().__init__()
        raise NotImplementedError("TODO: Task 3")

    def forward(self, x):
        raise NotImplementedError("TODO: Task 3")


# ---------------------------------------------------------------------------
# Task 4: multi-head attention with weight splits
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

    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        raise NotImplementedError("TODO: Task 4")

    def forward(self, x):
        raise NotImplementedError("TODO: Task 4")
