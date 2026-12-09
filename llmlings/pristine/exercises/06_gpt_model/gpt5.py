"""GPT model 5: greedy text generation

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/01_main-chapter-code/ch04.ipynb (sections 4.1 to 4.7).

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/06_gpt_model/gpt5.py`.
"""


import torch
import torch.nn as nn
from llms_from_scratch.ch03 import MultiHeadAttention


# ---------------------------------------------------------------------------
# TODO: greedy text generation
# ---------------------------------------------------------------------------


def generate_text_simple(model: nn.Module, idx: torch.Tensor, max_new_tokens: int, context_size: int) -> torch.Tensor:
    """Append `max_new_tokens` greedily chosen tokens to `idx`.

    Args:
        model: a GPTModel (or any module mapping (b, t) ids to (b, t, vocab) logits).
        idx: LongTensor (batch, num_tokens), the prompt.
        max_new_tokens: how many tokens to generate.
        context_size: the most tokens the model may see at once.

    Returns:
        LongTensor (batch, num_tokens + max_new_tokens).

    Hint: in each step crop to idx[:, -context_size:], run the model under
    torch.no_grad(), take the logits of the last position, argmax with
    keepdim=True, and torch.cat onto idx.
    """
    raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import pytest
from llms_from_scratch import ch04


TINY = {"vocab_size": 60, "context_length": 8, "emb_dim": 16, "n_heads": 4,
        "n_layers": 2, "drop_rate": 0.0, "qkv_bias": False}


def test_generate_matches_reference():
    torch.manual_seed(0)
    model = ch04.GPTModel(TINY).eval()
    idx = torch.randint(0, 60, (2, 3))
    out = generate_text_simple(model, idx, max_new_tokens=10, context_size=8)
    assert out.shape == (2, 13)
    assert torch.equal(out[:, :3], idx)
    assert torch.equal(out, ch04.generate_text_simple(model, idx, 10, 8))


def test_crops_context():
    seen = []

    class Recorder(torch.nn.Module):
        def forward(self, idx):
            seen.append(idx.shape[1])
            logits = torch.zeros(idx.shape[0], idx.shape[1], 10)
            logits[:, :, 7] = 1.0
            return logits

    out = generate_text_simple(Recorder(), torch.tensor([[1, 2, 3, 4]]), 3, context_size=2)
    assert out.tolist() == [[1, 2, 3, 4, 7, 7, 7]]
    assert seen == [2, 2, 2]
