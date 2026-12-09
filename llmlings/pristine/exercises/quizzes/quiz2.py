"""Quiz 2: wiring a transformer block and counting parameters

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/01_main-chapter-code/ch04.ipynb (sections 4.5 and 4.6). This quiz reviews topics 05 and 06.

The attention, feed forward and layer norm pieces are given, imported from
the book's reference code. Your job is the part that is easy to get subtly
wrong: the pre-norm and shortcut wiring that joins them into one block. Then
you count the parameters of a GPT model, with and without weight tying.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/quizzes/quiz2.py`.
"""


from typing import Any

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Given: the building blocks from topics 05 and 06
# ---------------------------------------------------------------------------


from llms_from_scratch.ch04 import FeedForward, LayerNorm, MultiHeadAttention


# ---------------------------------------------------------------------------
# TODO: the transformer block
# ---------------------------------------------------------------------------


class TransformerBlock(nn.Module):
    """One GPT transformer block: attention and feed forward, each with a shortcut.

    Required attribute names (the tests copy weights by name):
        self.att: MultiHeadAttention(d_in=emb_dim, d_out=emb_dim,
                  context_length=context_length, num_heads=n_heads,
                  dropout=drop_rate, qkv_bias=qkv_bias), all read from cfg
        self.ff: FeedForward(cfg)
        self.norm1, self.norm2: LayerNorm(emb_dim)
        self.drop_shortcut: nn.Dropout(drop_rate)

    forward(x) takes x of shape (batch, num_tokens, emb_dim) and returns the
    same shape.

    Hint: GPT uses pre-norm. For each of the two sub-layers, normalize first,
    run the sub-layer, apply dropout, and only then add the original input
    back. Attention uses norm1, the feed forward uses norm2.
    """

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        raise NotImplementedError("TODO")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO")


# ---------------------------------------------------------------------------
# TODO: counting parameters
# ---------------------------------------------------------------------------


def count_parameters(model: nn.Module) -> int:
    """Return the total number of trainable values in `model` as an int.

    Hint: model.parameters() yields every weight tensor, and .numel() gives
    the number of values in one tensor.
    """
    raise NotImplementedError("TODO")


def count_parameters_tied(model: nn.Module) -> int:
    """Count the parameters of a GPTModel as if the output head were tied.

    GPT-2 reuses the token embedding matrix as the output layer (weight
    tying), so the out_head weights are not counted separately. Return the
    total count minus the number of values in model.out_head.weight.

    Hint: reuse count_parameters.
    """
    raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import pytest
from llms_from_scratch import ch04


TINY = {"vocab_size": 60, "context_length": 8, "emb_dim": 16, "n_heads": 4,
        "n_layers": 2, "drop_rate": 0.0, "qkv_bias": False}


def _randomize_norms(module: nn.Module) -> None:
    # LayerNorm starts as scale=1, shift=0. Random values make the wiring show.
    with torch.no_grad():
        for m in module.modules():
            if isinstance(m, LayerNorm):
                m.scale.normal_()
                m.shift.normal_()


def test_block_shape_and_names():
    block = TransformerBlock(TINY)
    names = set(dict(block.named_children()))
    assert {"att", "ff", "norm1", "norm2", "drop_shortcut"} <= names
    assert block(torch.randn(2, 5, 16)).shape == (2, 5, 16)


def test_block_matches_reference():
    torch.manual_seed(0)
    ref = ch04.TransformerBlock(TINY)
    _randomize_norms(ref)
    block = TransformerBlock(TINY)
    block.load_state_dict(ref.state_dict())
    x = torch.randn(3, 8, 16)
    assert torch.allclose(block(x), ref(x), atol=1e-5)
    assert torch.allclose(block(x[:, :4]), ref(x[:, :4]), atol=1e-5)


def test_block_has_shortcuts():
    # With the attention and feed forward outputs zeroed, a block with
    # shortcut connections passes its input through unchanged.
    block = TransformerBlock(TINY)
    with torch.no_grad():
        block.att.out_proj.weight.zero_()
        block.att.out_proj.bias.zero_()
        block.ff.layers[2].weight.zero_()
        block.ff.layers[2].bias.zero_()
    x = torch.randn(2, 6, 16)
    assert torch.allclose(block(x), x, atol=1e-6)


def test_blocks_inside_gpt_model():
    torch.manual_seed(1)
    ref = ch04.GPTModel(TINY)
    _randomize_norms(ref)
    model = ch04.GPTModel(TINY)
    model.trf_blocks = nn.Sequential(*[TransformerBlock(TINY) for _ in range(TINY["n_layers"])])
    model.load_state_dict(ref.state_dict())
    idx = torch.randint(0, 60, (2, 8))
    assert torch.allclose(model(idx), ref(idx), atol=1e-5)


def test_count_parameters():
    assert count_parameters(nn.Linear(3, 2)) == 8
    model = ch04.GPTModel(TINY)
    expected = sum(p.numel() for p in model.parameters())
    assert count_parameters(model) == expected
    assert isinstance(count_parameters(model), int)


def test_count_parameters_by_formula():
    # Per block: attention (3 * d * d + d * d + d), feed forward
    # (d * 4d + 4d + 4d * d + d), and two layer norms (2 * 2d).
    d, v, c, n = TINY["emb_dim"], TINY["vocab_size"], TINY["context_length"], TINY["n_layers"]
    per_block = (4 * d * d + d) + (8 * d * d + 5 * d) + 4 * d
    total = v * d + c * d + n * per_block + 2 * d + d * v
    model = ch04.GPTModel(TINY)
    assert count_parameters(model) == total
    assert count_parameters_tied(model) == total - d * v
