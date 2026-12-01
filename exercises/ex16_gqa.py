"""Exercise 16: grouped-query attention (GQA).

Read first: LLMs-from-scratch/ch04/04_gqa/README.md, then compare
ch04/04_gqa/gpt_with_kv_mha.py with ch04/04_gqa/gpt_with_kv_gqa.py and read
ch04/04_gqa/memory_estimator_gqa.py. The Llama 3 version is
GroupedQueryAttention in pkg/llms_from_scratch/llama3.py.

Run the tests: uv run pytest tests/test_ex16_gqa.py
"""

import torch
import torch.nn as nn

from llms_from_scratch.llama3 import apply_rope


# ---------------------------------------------------------------------------
# Task 1: how much memory does the KV cache need?
# ---------------------------------------------------------------------------
def kv_cache_bytes(batch, context_length, emb_dim, n_heads, n_kv_heads, n_layers, bytes_per_elem):
    """Total KV cache size in bytes across all layers.

    Args:
        batch: batch size.
        context_length: number of cached tokens.
        emb_dim, n_heads: head_dim is emb_dim // n_heads.
        n_kv_heads: number of key/value heads. MHA: n_heads. GQA: num_kv_groups.
        n_layers: number of transformer blocks.
        bytes_per_elem: 4 for fp32, 2 for bf16/fp16, 1 for fp8/int8.

    Returns:
        An int.

    Hint: per layer you store one key and one value tensor, each of shape
    (batch, n_kv_heads, context_length, head_dim).
    """
    raise NotImplementedError("TODO: Task 1")


# ---------------------------------------------------------------------------
# Task 2: share each key/value head across a group of query heads
# ---------------------------------------------------------------------------
def expand_kv(x, group_size):
    """Repeat each key/value head `group_size` times along the head dim.

    Args:
        x: tensor of shape (batch, num_kv_groups, seq_len, head_dim).
        group_size: num_heads // num_kv_groups.

    Returns:
        Tensor of shape (batch, num_kv_groups * group_size, seq_len, head_dim)
        where heads are ordered [K1, K1, K2, K2, ...] (for group_size 2),
        not [K1, K2, K1, K2].

    Hint: torch.repeat_interleave, not Tensor.repeat.
    """
    raise NotImplementedError("TODO: Task 2")


# ---------------------------------------------------------------------------
# Task 3: grouped-query attention with RoPE
# ---------------------------------------------------------------------------
class GroupedQueryAttention(nn.Module):
    """Causal attention where groups of query heads share key/value heads.

    Required attribute names (the tests copy weights from
    llms_from_scratch.llama3.GroupedQueryAttention):
        self.W_query: nn.Linear(d_in, d_out, bias=False)
        self.W_key: nn.Linear(d_in, num_kv_groups * head_dim, bias=False)
        self.W_value: nn.Linear(d_in, num_kv_groups * head_dim, bias=False)
        self.out_proj: nn.Linear(d_out, d_out, bias=False)
        self.num_heads, self.num_kv_groups, self.group_size, self.head_dim

    forward(x, mask, cos, sin):
        x: (batch, num_tokens, d_in)
        mask: bool tensor, True above the diagonal (positions to hide), at
            least (num_tokens, num_tokens)
        cos, sin: RoPE tables from llama3.compute_rope_params(head_dim, ...)
        returns (batch, num_tokens, d_out)

    Hint: reshape queries to (b, num_heads, T, head_dim) and keys/values to
    (b, num_kv_groups, T, head_dim). Apply RoPE to queries and keys before
    expanding the keys/values with expand_kv from Task 2. Then it is ordinary
    scaled dot-product attention with the mask sliced to [:T, :T].
    """

    def __init__(self, d_in, d_out, num_heads, num_kv_groups, dtype=None):
        super().__init__()
        raise NotImplementedError("TODO: Task 3")

    def forward(self, x, mask, cos, sin):
        raise NotImplementedError("TODO: Task 3")
