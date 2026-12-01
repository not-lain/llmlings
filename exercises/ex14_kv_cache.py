"""Exercise 14: a KV cache for faster generation.

Read first: LLMs-from-scratch/ch04/03_kv-cache/README.md and compare
ch04/03_kv-cache/gpt_ch04.py with ch04/03_kv-cache/gpt_with_kv_cache.py
(search for the "NEW" markers).

Run the tests: uv run pytest tests/test_ex14_kv_cache.py
"""

import torch
import torch.nn as nn

from llms_from_scratch.ch04 import FeedForward, LayerNorm


# ---------------------------------------------------------------------------
# Task 1: multi-head attention that caches keys and values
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

    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        raise NotImplementedError("TODO: Task 1")

    def forward(self, x, use_cache=False):
        raise NotImplementedError("TODO: Task 1")

    def reset_cache(self):
        raise NotImplementedError("TODO: Task 1")


# Given: the chapter 4 block, with use_cache passed through to attention.
class TransformerBlock(nn.Module):
    def __init__(self, cfg):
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

    def forward(self, x, use_cache=False):
        shortcut = x
        x = self.att(self.norm1(x), use_cache=use_cache)
        x = self.drop_shortcut(x) + shortcut

        shortcut = x
        x = self.ff(self.norm2(x))
        return self.drop_shortcut(x) + shortcut


# ---------------------------------------------------------------------------
# Task 2: a GPT model that tracks the current position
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

    def __init__(self, cfg):
        super().__init__()
        raise NotImplementedError("TODO: Task 2")

    def forward(self, in_idx, use_cache=False):
        raise NotImplementedError("TODO: Task 2")

    def reset_kv_cache(self):
        raise NotImplementedError("TODO: Task 2")


# ---------------------------------------------------------------------------
# Task 3: greedy generation that reuses the cache
# ---------------------------------------------------------------------------
def generate_text_simple_cached(model, idx, max_new_tokens, context_size=None, use_cache=True):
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
    raise NotImplementedError("TODO: Task 3")
