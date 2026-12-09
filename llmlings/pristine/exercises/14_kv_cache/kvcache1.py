"""KV cache 1: multi-head attention that caches keys and values

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/03_kv-cache/README.md and compare https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/03_kv-cache/gpt_ch04.py with https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/03_kv-cache/gpt_with_kv_cache.py (search for the "NEW" markers).

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/14_kv_cache/kvcache1.py`.
"""


from typing import Any

import torch
import torch.nn as nn
from llms_from_scratch.ch04 import FeedForward, LayerNorm


# ---------------------------------------------------------------------------
# TODO: multi-head attention that caches keys and values
# ---------------------------------------------------------------------------


class MultiHeadAttention(nn.Module):
    """Causal multi-head attention with an optional KV cache.

    Required attribute names (the tests copy weights by name):
        self.W_query, self.W_key, self.W_value: nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj: nn.Linear(d_out, d_out)
        self.dropout: nn.Dropout(dropout)
        self.mask: causal mask buffer of shape (context_length, context_length),
            registered with persistent=False so it is not part of the state dict
        self.cache_k, self.cache_v: cached keys and values, None when empty
            (non-persistent buffers or plain attributes)
        self.ptr_current_pos: int, number of tokens already in the cache

    forward(x, use_cache=False) takes x of shape (batch, num_tokens, d_in) and
    returns (batch, num_tokens, d_out).
      - use_cache=False: behave exactly like the chapter 3 MultiHeadAttention.
      - use_cache=True: append the new keys/values to the cache, attend over
        all cached keys, and advance ptr_current_pos by num_tokens.

    reset_cache() empties the cache and sets ptr_current_pos back to 0.

    Hint: with a cache, the queries are for positions
    ptr_current_pos ... ptr_current_pos + num_tokens - 1, while the keys cover
    positions 0 ... num_tokens_K - 1. So slice the mask as
    mask[ptr:ptr + num_tokens_Q, :num_tokens_K] instead of
    mask[:num_tokens_Q, :num_tokens_K]. Concatenate along the token dimension.
    """

    def __init__(self, d_in: int, d_out: int, context_length: int, dropout: float, num_heads: int, qkv_bias: bool = False) -> None:
        super().__init__()
        raise NotImplementedError("TODO")

    def forward(self, x: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
        raise NotImplementedError("TODO")

    def reset_cache(self) -> None:
        raise NotImplementedError("TODO")


# Given: the chapter 4 block, with use_cache passed through to attention.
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


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import pytest


def copy_weights(dst: nn.Module, src: nn.Module) -> None:
    # Reference modules may keep the causal mask in their state dict; ours must not.
    missing, unexpected = dst.load_state_dict(src.state_dict(), strict=False)
    assert not missing, f"missing keys: {missing}"
    assert all(k.endswith("mask") for k in unexpected), f"unexpected keys: {unexpected}"


def make_attention() -> tuple[MultiHeadAttention, nn.Module]:
    from llms_from_scratch.ch03 import MultiHeadAttention as RefMHA

    torch.manual_seed(0)
    ref = RefMHA(16, 16, context_length=12, dropout=0.0, num_heads=4, qkv_bias=True)
    att = MultiHeadAttention(16, 16, context_length=12, dropout=0.0, num_heads=4, qkv_bias=True)
    copy_weights(att, ref)
    return att, ref


def test_no_cache_matches_reference():
    att, ref = make_attention()
    x = torch.randn(2, 7, 16)
    assert torch.allclose(att(x), ref(x), atol=1e-6)
    assert "mask" not in "".join(att.state_dict().keys())


def test_cached_chunks_match_full_pass():
    att, _ = make_attention()
    x = torch.randn(2, 9, 16)
    full = att(x)

    att.reset_cache()
    pieces = [att(x[:, :4], use_cache=True)]
    assert att.ptr_current_pos == 4
    for t in range(4, 9):
        pieces.append(att(x[:, t:t + 1], use_cache=True))
    assert att.ptr_current_pos == 9
    assert att.cache_k.shape[0] == 2 and 9 in att.cache_k.shape
    assert torch.allclose(torch.cat(pieces, dim=1), full, atol=1e-5)


def test_reset_cache():
    att, _ = make_attention()
    x = torch.randn(1, 5, 16)
    first = att(x, use_cache=True)
    att.reset_cache()
    assert att.cache_k is None and att.cache_v is None
    assert att.ptr_current_pos == 0
    assert torch.allclose(att(x, use_cache=True), first, atol=1e-6)
