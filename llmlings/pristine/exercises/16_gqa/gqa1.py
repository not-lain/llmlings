"""Grouped-query attention 1: how much memory does the KV cache need?

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/04_gqa/README.md, then compare https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/04_gqa/gpt_with_kv_mha.py with https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/04_gqa/gpt_with_kv_gqa.py and read https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/04_gqa/memory_estimator_gqa.py. The Llama 3 version is GroupedQueryAttention in https://github.com/rasbt/LLMs-from-scratch/blob/main/pkg/llms_from_scratch/llama3.py.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/16_gqa/gqa1.py`.
"""


import torch
import torch.nn as nn
from llms_from_scratch.llama3 import apply_rope


# ---------------------------------------------------------------------------
# TODO: how much memory does the KV cache need?
# ---------------------------------------------------------------------------


def kv_cache_bytes(
    batch: int,
    context_length: int,
    emb_dim: int,
    n_heads: int,
    n_kv_heads: int,
    n_layers: int,
    bytes_per_elem: int,
) -> int:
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
    raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import pytest
import torch.nn.functional as F
from llms_from_scratch.llama3 import apply_rope, compute_rope_params


def test_kv_cache_bytes():
    # GPT-2 small, fp32: 2 * 12 heads * 1024 tokens * 64 dims * 4 bytes * 12 layers
    assert kv_cache_bytes(1, 1024, 768, 12, 12, 12, 4) == 75_497_472
    # Llama 3.2 1B at full context in bf16: MHA vs GQA with 8 kv heads
    mha = kv_cache_bytes(1, 131_072, 2048, 32, 32, 16, 2)
    gqa = kv_cache_bytes(1, 131_072, 2048, 32, 8, 16, 2)
    assert mha == 17_179_869_184
    assert gqa == 4_294_967_296
    assert kv_cache_bytes(4, 131_072, 2048, 32, 8, 16, 2) == 4 * gqa
