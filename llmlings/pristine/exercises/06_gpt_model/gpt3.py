"""GPT model 3: the GPT model

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/01_main-chapter-code/ch04.ipynb (sections 4.1 to 4.7).

The code under "Given" comes from the earlier exercises in this topic, already
solved, so this file works on its own.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/06_gpt_model/gpt3.py`.
"""


from typing import Any

import torch
import torch.nn as nn
from llms_from_scratch.ch03 import MultiHeadAttention


# ---------------------------------------------------------------------------
# Given: solved in earlier exercises
# ---------------------------------------------------------------------------


class LayerNorm(nn.Module):
    def __init__(self, emb_dim: int) -> None:
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        return self.scale * (x - mean) / torch.sqrt(var + self.eps) + self.shift


class GELU(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 0.5 * x * (1 + torch.tanh(
            (2.0 / torch.pi) ** 0.5 * (x + 0.044715 * torch.pow(x, 3))
        ))


class FeedForward(nn.Module):
    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
            GELU(),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class TransformerBlock(nn.Module):
    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"],
        )
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_shortcut(self.att(self.norm1(x)))
        x = x + self.drop_shortcut(self.ff(self.norm2(x)))
        return x


# ---------------------------------------------------------------------------
# TODO: the GPT model
# ---------------------------------------------------------------------------


class GPTModel(nn.Module):
    """Embeddings, n_layers transformer blocks, final norm, and output head.

    Required attribute names:
        self.tok_emb: nn.Embedding(vocab_size, emb_dim)
        self.pos_emb: nn.Embedding(context_length, emb_dim)
        self.drop_emb: nn.Dropout(drop_rate)
        self.trf_blocks: nn.Sequential of n_layers TransformerBlock(cfg)
        self.final_norm: LayerNorm(emb_dim)
        self.out_head: nn.Linear(emb_dim, vocab_size, bias=False)

    forward(in_idx) takes token ids (batch, seq_len) and returns logits of
    shape (batch, seq_len, vocab_size).

    Hint: tok_emb(in_idx) + pos_emb(arange(seq_len)), then dropout, blocks,
    final_norm, out_head.
    """

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        raise NotImplementedError("TODO")

    def forward(self, in_idx: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import pytest
from llms_from_scratch import ch04


TINY = {"vocab_size": 60, "context_length": 8, "emb_dim": 16, "n_heads": 4,
        "n_layers": 2, "drop_rate": 0.0, "qkv_bias": False}


def test_gpt_matches_reference():
    torch.manual_seed(0)
    ref = ch04.GPTModel(TINY)
    model = GPTModel(TINY)
    model.load_state_dict(ref.state_dict())
    idx = torch.randint(0, 60, (3, 8))
    out = model(idx)
    assert out.shape == (3, 8, 60)
    assert torch.allclose(out, ref(idx), atol=1e-5)
    assert torch.allclose(model(idx[:, :3]), ref(idx[:, :3]), atol=1e-5)
