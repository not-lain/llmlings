"""Grouped-query attention 2: share each key/value head across a group of query heads

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/04_gqa/README.md, then compare https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/04_gqa/gpt_with_kv_mha.py with https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/04_gqa/gpt_with_kv_gqa.py and read https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/04_gqa/memory_estimator_gqa.py. The Llama 3 version is GroupedQueryAttention in https://github.com/rasbt/LLMs-from-scratch/blob/main/pkg/llms_from_scratch/llama3.py.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/16_gqa/gqa2.py`.
"""


import torch
import torch.nn as nn
from llms_from_scratch.llama3 import apply_rope


# ---------------------------------------------------------------------------
# TODO: share each key/value head across a group of query heads
# ---------------------------------------------------------------------------


def expand_kv(x: torch.Tensor, group_size: int) -> torch.Tensor:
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
    raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import pytest
import torch.nn.functional as F
from llms_from_scratch.llama3 import apply_rope, compute_rope_params


def test_expand_kv_order():
    x = torch.arange(2.0).view(1, 2, 1, 1).expand(1, 2, 3, 4)
    out = expand_kv(x, 3)
    assert out.shape == (1, 6, 3, 4)
    assert out[0, :, 0, 0].tolist() == [0, 0, 0, 1, 1, 1]
