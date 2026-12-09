"""Attention 1: simplified self-attention without trainable weights

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch03/01_main-chapter-code/ch03.ipynb (sections 3.3 to 3.6) and https://github.com/rasbt/LLMs-from-scratch/blob/main/ch03/01_main-chapter-code/multihead-attention.ipynb.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/05_attention/attention1.py`.
"""


import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# TODO: simplified self-attention without trainable weights
# ---------------------------------------------------------------------------


def simple_attention(inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
    raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import pytest
from llms_from_scratch import ch03


# The "Your journey starts with one step" embeddings from section 3.3
INPUTS = torch.tensor(
    [[0.43, 0.15, 0.89],
     [0.55, 0.87, 0.66],
     [0.57, 0.85, 0.64],
     [0.22, 0.58, 0.33],
     [0.77, 0.25, 0.10],
     [0.05, 0.80, 0.55]]
)


def test_matches_book_values():
    scores, weights, context = simple_attention(INPUTS)
    assert scores.shape == (6, 6) and weights.shape == (6, 6) and context.shape == (6, 3)
    expected_scores = torch.tensor([0.9544, 1.4950, 1.4754, 0.8434, 0.7070, 1.0865])
    assert torch.allclose(scores[1], expected_scores, atol=1e-4)
    assert torch.allclose(context[1], torch.tensor([0.4419, 0.6515, 0.5683]), atol=1e-4)


def test_properties():
    torch.manual_seed(0)
    x = torch.randn(5, 4)
    scores, weights, context = simple_attention(x)
    assert torch.allclose(scores, scores.T)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(5))
    expected = torch.stack([(weights[i][:, None] * x).sum(0) for i in range(5)])
    assert torch.allclose(context, expected, atol=1e-6)
