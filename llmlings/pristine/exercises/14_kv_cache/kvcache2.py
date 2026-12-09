"""KV cache 2: a GPT model that tracks the current position

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/03_kv-cache/README.md and compare https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/03_kv-cache/gpt_ch04.py with https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/03_kv-cache/gpt_with_kv_cache.py (search for the "NEW" markers).

The code under "Given" comes from the earlier exercises in this topic, already
solved, so this file works on its own.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/14_kv_cache/kvcache2.py`.
"""


from typing import Any

import torch
import torch.nn as nn
from llms_from_scratch.ch04 import FeedForward, LayerNorm


# ---------------------------------------------------------------------------
# Given: solved in earlier exercises
# ---------------------------------------------------------------------------


class MultiHeadAttention(nn.Module):
    def __init__(self, d_in: int, d_out: int, context_length: int, dropout: float, num_heads: int, qkv_bias: bool = False) -> None:
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length, dtype=torch.bool), diagonal=1),
            persistent=False,
        )
        self.register_buffer("cache_k", None, persistent=False)
        self.register_buffer("cache_v", None, persistent=False)
        self.ptr_current_pos = 0

    def forward(self, x: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
        b, num_tokens, _ = x.shape
        queries = self.W_query(x).view(b, num_tokens, self.num_heads, self.head_dim)
        keys = self.W_key(x).view(b, num_tokens, self.num_heads, self.head_dim)
        values = self.W_value(x).view(b, num_tokens, self.num_heads, self.head_dim)

        if use_cache:
            if self.cache_k is None:
                self.cache_k, self.cache_v = keys, values
            else:
                self.cache_k = torch.cat([self.cache_k, keys], dim=1)
                self.cache_v = torch.cat([self.cache_v, values], dim=1)
            keys, values = self.cache_k, self.cache_v

        queries = queries.transpose(1, 2)
        keys = keys.transpose(1, 2)
        values = values.transpose(1, 2)

        attn_scores = queries @ keys.transpose(2, 3)
        num_tokens_K = keys.shape[-2]
        start = self.ptr_current_pos if use_cache else 0
        mask = self.mask[start:start + num_tokens, :num_tokens_K]
        if use_cache:
            self.ptr_current_pos += num_tokens
        attn_scores = attn_scores.masked_fill(mask, -torch.inf)

        attn_weights = torch.softmax(attn_scores / self.head_dim**0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        context_vec = (attn_weights @ values).transpose(1, 2)
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
        return self.out_proj(context_vec)

    def reset_cache(self) -> None:
        self.cache_k, self.cache_v = None, None
        self.ptr_current_pos = 0


class TransformerBlock(nn.Module):
    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"])
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
        shortcut = x
        x = self.att(self.norm1(x), use_cache=use_cache)
        x = self.drop_shortcut(x) + shortcut

        shortcut = x
        x = self.ff(self.norm2(x))
        return self.drop_shortcut(x) + shortcut


# ---------------------------------------------------------------------------
# TODO: a GPT model that tracks the current position
# ---------------------------------------------------------------------------


class GPTModel(nn.Module):
    """The chapter 4 GPT model, extended for KV caching.

    Required attribute names (the tests copy weights by name):
        self.tok_emb: nn.Embedding(vocab_size, emb_dim)
        self.pos_emb: nn.Embedding(context_length, emb_dim)
        self.drop_emb: nn.Dropout(drop_rate)
        self.trf_blocks: nn.ModuleList of TransformerBlock(cfg)
        self.final_norm: LayerNorm(emb_dim)
        self.out_head: nn.Linear(emb_dim, vocab_size, bias=False)
        self.current_pos: int, starts at 0

    forward(in_idx, use_cache=False) returns logits of shape
    (batch, seq_len, vocab_size).
      - use_cache=False: positions are 0 ... seq_len - 1.
      - use_cache=True: positions are current_pos ... current_pos + seq_len - 1,
        then current_pos advances by seq_len.

    reset_kv_cache() resets every block's attention cache and current_pos.

    Hint: nn.Sequential only passes one argument, so loop over the
    ModuleList and call blk(x, use_cache=use_cache).
    """

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        raise NotImplementedError("TODO")

    def forward(self, in_idx: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
        raise NotImplementedError("TODO")

    def reset_kv_cache(self) -> None:
        raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import pytest


CFG = {"vocab_size": 50, "context_length": 16, "emb_dim": 16, "n_heads": 4,
       "n_layers": 2, "drop_rate": 0.0, "qkv_bias": True}


def copy_weights(dst: nn.Module, src: nn.Module) -> None:
    # Reference modules may keep the causal mask in their state dict; ours must not.
    missing, unexpected = dst.load_state_dict(src.state_dict(), strict=False)
    assert not missing, f"missing keys: {missing}"
    assert all(k.endswith("mask") for k in unexpected), f"unexpected keys: {unexpected}"


def make_models() -> tuple[GPTModel, nn.Module]:
    from llms_from_scratch.kv_cache.gpt2 import GPTModel as RefGPT

    torch.manual_seed(123)
    ref = RefGPT(CFG).eval()
    model = GPTModel(CFG).eval()
    copy_weights(model, ref)
    return model, ref


def test_logits_match_reference():
    model, ref = make_models()
    idx = torch.randint(0, 50, (2, 10))
    with torch.no_grad():
        assert torch.allclose(model(idx), ref(idx), atol=1e-5)


def test_cached_logits_match_reference_cache():
    from llms_from_scratch.kv_cache.gpt2 import KVCache

    model, ref = make_models()
    idx = torch.randint(0, 50, (2, 10))
    cache = KVCache(n_layers=CFG["n_layers"])
    ref.reset_kv_cache()
    model.reset_kv_cache()
    with torch.no_grad():
        for chunk in (idx[:, :6], idx[:, 6:7], idx[:, 7:10]):
            assert torch.allclose(model(chunk, use_cache=True), ref(chunk, cache=cache), atol=1e-5)
    assert model.current_pos == 10


def test_reset_kv_cache():
    model, _ = make_models()
    idx = torch.randint(0, 50, (1, 6))
    with torch.no_grad():
        first = model(idx, use_cache=True)
        model.reset_kv_cache()
        assert model.current_pos == 0
        assert all(blk.att.cache_k is None and blk.att.ptr_current_pos == 0
                   for blk in model.trf_blocks)
        assert torch.allclose(model(idx, use_cache=True), first, atol=1e-6)
