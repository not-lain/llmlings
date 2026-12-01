"""Exercise 04: token and positional embeddings.

Read first: LLMs-from-scratch/ch02/01_main-chapter-code/ch02.ipynb (sections 2.7 and 2.8)
and ch02/03_bonus_embedding-vs-matmul/embeddings-and-linear-layers.ipynb.

Run the tests: uv run pytest tests/test_ex04_embeddings.py
"""

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Task 1: an embedding lookup is a one-hot matrix multiplication
# ---------------------------------------------------------------------------
def one_hot_embed(token_ids, weight):
    """Embed `token_ids` using only one-hot encoding and a matmul (no indexing).

    Args:
        token_ids: LongTensor of shape (n,).
        weight: FloatTensor of shape (vocab_size, emb_dim).

    Returns:
        FloatTensor of shape (n, emb_dim), equal to `weight[token_ids]`.

    Hint: torch.nn.functional.one_hot(...) gives a (n, vocab_size) tensor.
    Convert it to float before multiplying.
    """
    raise NotImplementedError("TODO: Task 1")


# ---------------------------------------------------------------------------
# Task 2: GPT-style input embeddings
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

    def __init__(self, vocab_size, emb_dim, context_length):
        super().__init__()
        raise NotImplementedError("TODO: Task 2")

    def forward(self, in_idx):
        raise NotImplementedError("TODO: Task 2")
