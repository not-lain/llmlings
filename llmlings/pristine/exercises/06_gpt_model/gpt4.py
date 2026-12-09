"""GPT model 4: count the parameters from the config alone

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/01_main-chapter-code/ch04.ipynb (sections 4.1 to 4.7).

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/06_gpt_model/gpt4.py`.
"""


from typing import Any

import torch
import torch.nn as nn
from llms_from_scratch.ch03 import MultiHeadAttention


# ---------------------------------------------------------------------------
# TODO: count the parameters from the config alone
# ---------------------------------------------------------------------------


def count_parameters(cfg: dict[str, Any], weight_tying: bool = False) -> int:
    """Return the number of trainable parameters of GPTModel(cfg), without building it.

    Args:
        cfg: config dict.
        weight_tying: if True, the output head reuses tok_emb.weight (as in
            the original GPT-2), so do not count out_head separately.

    Returns:
        int. For GPT_CONFIG_124M (vocab 50257, context 1024, emb 768, 12 heads,
        12 layers, qkv_bias False) this is 163,009,536, or 124,412,160 with
        weight tying.

    Hint: add up embeddings, per-block attention (q, k, v, out_proj with its
    bias), feed forward (two Linear layers with biases), two LayerNorms per
    block (scale and shift), the final norm, and the output head.
    """
    raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import pytest
from llms_from_scratch import ch04


TINY = {"vocab_size": 60, "context_length": 8, "emb_dim": 16, "n_heads": 4,
        "n_layers": 2, "drop_rate": 0.0, "qkv_bias": False}


GPT_CONFIG_124M = {"vocab_size": 50257, "context_length": 1024, "emb_dim": 768,
                   "n_heads": 12, "n_layers": 12, "drop_rate": 0.1, "qkv_bias": False}


@pytest.mark.parametrize("qkv_bias", [False, True])
@pytest.mark.parametrize("weight_tying", [False, True])
def test_count_matches_reference_model(qkv_bias, weight_tying):
    cfg = {**TINY, "qkv_bias": qkv_bias, "n_layers": 3}
    model = ch04.GPTModel(cfg)
    expected = sum(p.numel() for p in model.parameters())
    if weight_tying:
        expected -= model.out_head.weight.numel()
    assert count_parameters(cfg, weight_tying=weight_tying) == expected


def test_gpt2_124m():
    assert count_parameters(GPT_CONFIG_124M) == 163_009_536
    assert count_parameters(GPT_CONFIG_124M, weight_tying=True) == 124_412_160
