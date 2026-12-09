"""Loading weights 2: split the fused attention projection

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/01_main-chapter-code/ch05.ipynb (section 5.5).

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/09_loading_weights/weights2.py`.
"""


import numpy as np
import torch


# ---------------------------------------------------------------------------
# TODO: split the fused attention projection
# ---------------------------------------------------------------------------


def split_qkv(c_attn: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split a fused c_attn weight or bias into (q, k, v) along the last axis.

    Args:
        c_attn: numpy array of shape (emb_dim, 3*emb_dim) or (3*emb_dim,).

    Returns:
        A tuple of three numpy arrays, each with last dimension emb_dim.

    Hint: np.split(c_attn, 3, axis=-1).
    """
    raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import pytest
from llms_from_scratch import ch05
from llms_from_scratch.ch04 import GPTModel


def test_split_weight_and_bias():
    w = np.arange(4 * 12, dtype=np.float32).reshape(4, 12)
    q, k, v = split_qkv(w)
    assert q.shape == k.shape == v.shape == (4, 4)
    assert np.array_equal(np.concatenate([q, k, v], axis=-1), w)
    q_b, k_b, v_b = split_qkv(np.arange(12))
    assert q_b.tolist() == [0, 1, 2, 3] and v_b.tolist() == [8, 9, 10, 11]
