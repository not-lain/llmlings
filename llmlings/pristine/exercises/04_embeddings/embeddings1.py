"""Embeddings 1: an embedding lookup is a one-hot matrix multiplication

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch02/01_main-chapter-code/ch02.ipynb (sections 2.7 and 2.8) and https://github.com/rasbt/LLMs-from-scratch/blob/main/ch02/03_bonus_embedding-vs-matmul/embeddings-and-linear-layers.ipynb.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/04_embeddings/embeddings1.py`.
"""


import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# TODO: an embedding lookup is a one-hot matrix multiplication
# ---------------------------------------------------------------------------


def one_hot_embed(token_ids: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Embed `token_ids` using only one-hot encoding and a matmul (no indexing).

    Args:
        token_ids: LongTensor of shape (n,).
        weight: FloatTensor of shape (vocab_size, emb_dim).

    Returns:
        FloatTensor of shape (n, emb_dim), equal to `weight[token_ids]`.

    Hint: torch.nn.functional.one_hot(...) gives a (n, vocab_size) tensor.
    Convert it to float before multiplying.
    """
    raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import pytest


def test_one_hot_matches_lookup():
    torch.manual_seed(0)
    weight = torch.randn(10, 4)
    ids = torch.tensor([3, 0, 9, 3])
    out = one_hot_embed(ids, weight)
    assert out.shape == (4, 4)
    assert torch.allclose(out, weight[ids])
