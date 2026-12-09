"""Grouped-query attention 3: grouped-query attention with RoPE

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/04_gqa/README.md, then compare https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/04_gqa/gpt_with_kv_mha.py with https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/04_gqa/gpt_with_kv_gqa.py and read https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/04_gqa/memory_estimator_gqa.py. The Llama 3 version is GroupedQueryAttention in https://github.com/rasbt/LLMs-from-scratch/blob/main/pkg/llms_from_scratch/llama3.py.

The code under "Given" comes from the earlier exercises in this topic, already
solved, so this file works on its own.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/16_gqa/gqa3.py`.
"""


import torch
import torch.nn as nn
from llms_from_scratch.llama3 import apply_rope


# ---------------------------------------------------------------------------
# Given: solved in earlier exercises
# ---------------------------------------------------------------------------


def expand_kv(x: torch.Tensor, group_size: int) -> torch.Tensor:
    return x.repeat_interleave(group_size, dim=1)


# ---------------------------------------------------------------------------
# TODO: grouped-query attention with RoPE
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

    def __init__(
        self, d_in: int, d_out: int, num_heads: int, num_kv_groups: int, dtype: torch.dtype | None = None
    ) -> None:
        super().__init__()
        raise NotImplementedError("TODO")

    def forward(self, x: torch.Tensor, mask: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import pytest
import torch.nn.functional as F
from llms_from_scratch.llama3 import apply_rope, compute_rope_params


def causal_mask(n: int) -> torch.Tensor:
    return torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)


def test_matches_llama3_gqa():
    from llms_from_scratch.llama3 import GroupedQueryAttention as RefGQA

    torch.manual_seed(0)
    ref = RefGQA(d_in=16, d_out=32, num_heads=8, num_kv_groups=2)
    att = GroupedQueryAttention(d_in=16, d_out=32, num_heads=8, num_kv_groups=2)
    att.load_state_dict(ref.state_dict())
    assert att.W_key.weight.shape == (8, 16)

    cos, sin = compute_rope_params(head_dim=4, context_length=12)
    x = torch.randn(2, 10, 16)
    mask = causal_mask(12)
    assert torch.allclose(att(x, mask, cos, sin), ref(x, mask, cos, sin), atol=1e-6)


def test_one_group_per_head_is_mha_with_rope():
    torch.manual_seed(0)
    att = GroupedQueryAttention(d_in=16, d_out=16, num_heads=4, num_kv_groups=4)
    cos, sin = compute_rope_params(head_dim=4, context_length=8)
    x = torch.randn(2, 8, 16)

    def heads(t):
        return t.view(2, 8, 4, 4).transpose(1, 2)

    q = apply_rope(heads(att.W_query(x)), cos, sin)
    k = apply_rope(heads(att.W_key(x)), cos, sin)
    v = heads(att.W_value(x))
    ctx = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    expected = att.out_proj(ctx.transpose(1, 2).reshape(2, 8, 16))

    assert torch.allclose(att(x, causal_mask(8), cos, sin), expected, atol=1e-5)


def test_gqa_equals_mha_with_duplicated_kv_weights():
    torch.manual_seed(0)
    gqa = GroupedQueryAttention(d_in=16, d_out=16, num_heads=4, num_kv_groups=2)
    mha = GroupedQueryAttention(d_in=16, d_out=16, num_heads=4, num_kv_groups=4)
    with torch.no_grad():
        mha.W_query.weight.copy_(gqa.W_query.weight)
        mha.out_proj.weight.copy_(gqa.out_proj.weight)
        for name in ("W_key", "W_value"):
            w = getattr(gqa, name).weight.view(2, 4, 16)  # (groups, head_dim, d_in)
            getattr(mha, name).weight.copy_(w.repeat_interleave(2, dim=0).reshape(16, 16))

    cos, sin = compute_rope_params(head_dim=4, context_length=6)
    x = torch.randn(1, 6, 16)
    mask = causal_mask(6)
    assert torch.allclose(gqa(x, mask, cos, sin), mha(x, mask, cos, sin), atol=1e-5)


def test_is_causal():
    torch.manual_seed(0)
    att = GroupedQueryAttention(d_in=8, d_out=8, num_heads=2, num_kv_groups=1)
    cos, sin = compute_rope_params(head_dim=4, context_length=6)
    x = torch.randn(1, 6, 8)
    x2 = x.clone()
    x2[:, 4:] = torch.randn(1, 2, 8)
    mask = causal_mask(6)
    assert torch.allclose(att(x, mask, cos, sin)[:, :4], att(x2, mask, cos, sin)[:, :4], atol=1e-6)
