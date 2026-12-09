"""Embeddings 2: GPT-style input embeddings

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch02/01_main-chapter-code/ch02.ipynb (sections 2.7 and 2.8) and https://github.com/rasbt/LLMs-from-scratch/blob/main/ch02/03_bonus_embedding-vs-matmul/embeddings-and-linear-layers.ipynb.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/04_embeddings/embeddings2.py`.
"""


import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# TODO: GPT-style input embeddings
# ---------------------------------------------------------------------------


class InputEmbedding(nn.Module):
    """Token embeddings plus learned absolute positional embeddings.

    Required attribute names (the tests copy weights by name):
        self.tok_emb: nn.Embedding(vocab_size, emb_dim)
        self.pos_emb: nn.Embedding(context_length, emb_dim)

    forward(in_idx) takes a LongTensor of shape (batch, seq_len) and returns
    a tensor of shape (batch, seq_len, emb_dim).

    Hint: position ids are torch.arange(seq_len). Create them on the same
    device as `in_idx`. Broadcasting adds them to every batch row.
    """

    def __init__(self, vocab_size: int, emb_dim: int, context_length: int) -> None:
        super().__init__()
        raise NotImplementedError("TODO")

    def forward(self, in_idx: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import pytest


def test_shape():
    emb = InputEmbedding(vocab_size=50, emb_dim=8, context_length=6)
    out = emb(torch.randint(0, 50, (2, 5)))
    assert out.shape == (2, 5, 8)


def test_matches_gpt_model_embedding():
    from llms_from_scratch.ch04 import GPTModel

    cfg = {"vocab_size": 50, "context_length": 6, "emb_dim": 8, "n_heads": 2,
           "n_layers": 1, "drop_rate": 0.0, "qkv_bias": False}
    torch.manual_seed(0)
    ref = GPTModel(cfg)
    emb = InputEmbedding(50, 8, 6)
    emb.tok_emb.load_state_dict(ref.tok_emb.state_dict())
    emb.pos_emb.load_state_dict(ref.pos_emb.state_dict())

    idx = torch.randint(0, 50, (3, 6))
    expected = ref.tok_emb(idx) + ref.pos_emb(torch.arange(6))
    assert torch.allclose(emb(idx), expected)


def test_same_token_differs_by_position():
    torch.manual_seed(0)
    emb = InputEmbedding(50, 8, 6)
    out = emb(torch.tensor([[7, 7]]))
    assert not torch.allclose(out[0, 0], out[0, 1])
