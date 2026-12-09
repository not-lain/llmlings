"""KV cache 3: greedy generation that reuses the cache

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/03_kv-cache/README.md and compare https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/03_kv-cache/gpt_ch04.py with https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/03_kv-cache/gpt_with_kv_cache.py (search for the "NEW" markers).

The code under "Given" comes from the earlier exercises in this topic, already
solved, so this file works on its own.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/14_kv_cache/kvcache3.py`.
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


class GPTModel(nn.Module):
    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        self.trf_blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg["n_layers"])])
        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)
        self.current_pos = 0

    def forward(self, in_idx: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
        seq_len = in_idx.shape[1]
        start = self.current_pos if use_cache else 0
        pos_ids = torch.arange(start, start + seq_len, device=in_idx.device)
        if use_cache:
            self.current_pos += seq_len

        x = self.drop_emb(self.tok_emb(in_idx) + self.pos_emb(pos_ids))
        for blk in self.trf_blocks:
            x = blk(x, use_cache=use_cache)
        return self.out_head(self.final_norm(x))

    def reset_kv_cache(self) -> None:
        for blk in self.trf_blocks:
            blk.att.reset_cache()
        self.current_pos = 0


# ---------------------------------------------------------------------------
# TODO: greedy generation that reuses the cache
# ---------------------------------------------------------------------------


def generate_text_simple_cached(model: GPTModel, idx: torch.Tensor, max_new_tokens: int, context_size: int | None = None, use_cache: bool = True) -> torch.Tensor:
    """Greedy decoding, feeding only the newest token once the cache is primed.

    Args:
        model: a GPTModel from Task 2.
        idx: LongTensor of shape (batch, n_tokens), the prompt.
        max_new_tokens: number of tokens to generate.
        context_size: optional cap on the context, defaults to
            model.pos_emb.num_embeddings.
        use_cache: if False, recompute the full (cropped) context every step.

    Returns:
        LongTensor of shape (batch, n_tokens + max_new_tokens).

    Hint: put the model in eval mode and use torch.no_grad(). With the cache:
    reset it, run the prompt once with use_cache=True, then loop: take the
    argmax of the last logits, append it, and feed only that token
    (shape (batch, 1)) back with use_cache=True. The cache cannot slide, so
    the prompt plus generated tokens must fit in the context.
    """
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


def test_cached_generation_matches_uncached_reference():
    from llms_from_scratch.ch04 import GPTModel as Ch04GPT, generate_text_simple

    torch.manual_seed(7)
    ref = Ch04GPT(CFG).eval()
    model = GPTModel(CFG)
    copy_weights(model, ref)

    idx = torch.randint(0, 50, (2, 5))
    with torch.no_grad():
        expected = generate_text_simple(ref, idx, max_new_tokens=10, context_size=16)
    cached = generate_text_simple_cached(model, idx, max_new_tokens=10)
    assert cached.shape == (2, 15)
    assert torch.equal(cached, expected)
    assert torch.equal(generate_text_simple_cached(model, idx, 10, use_cache=False), expected)


def test_repeat_generation_resets_cache():
    model, _ = make_models()
    idx = torch.randint(0, 50, (1, 4))
    first = generate_text_simple_cached(model, idx, max_new_tokens=8)
    second = generate_text_simple_cached(model, idx, max_new_tokens=8)
    assert torch.equal(first, second)
