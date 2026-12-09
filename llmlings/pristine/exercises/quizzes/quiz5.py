"""Quiz 5: a Llama block, its KV cache, and an MoE upgrade

Read first: nothing new. This quiz mixes topics 14 to 17 (KV cache, Llama
parts, grouped-query attention, mixture of experts). If you get stuck, look
back at gqa1.py, gqa3.py and moe3.py, and at TransformerBlock in
https://github.com/rasbt/LLMs-from-scratch/blob/main/pkg/llms_from_scratch/llama3.py.

The code under "Given" comes from earlier topics, already solved.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/quizzes/quiz5.py`.
"""


from typing import Any

import torch
import torch.nn as nn
from llms_from_scratch.llama3 import FeedForward, GroupedQueryAttention


# ---------------------------------------------------------------------------
# Given: solved in earlier exercises
# ---------------------------------------------------------------------------


def route(scores: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    topk_scores, topk_indices = torch.topk(scores, k, dim=-1)
    return torch.softmax(topk_scores, dim=-1), topk_indices


class MoEFeedForward(nn.Module):
    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        self.num_experts = cfg["num_experts"]
        self.num_experts_per_tok = cfg["num_experts_per_tok"]
        self.emb_dim = cfg["emb_dim"]
        hidden_dim = cfg["hidden_dim"]

        self.gate = nn.Linear(self.emb_dim, self.num_experts, bias=False)
        self.fc1 = nn.ModuleList(
            [nn.Linear(self.emb_dim, hidden_dim, bias=False) for _ in range(self.num_experts)])
        self.fc2 = nn.ModuleList(
            [nn.Linear(self.emb_dim, hidden_dim, bias=False) for _ in range(self.num_experts)])
        self.fc3 = nn.ModuleList(
            [nn.Linear(hidden_dim, self.emb_dim, bias=False) for _ in range(self.num_experts)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, T, _ = x.shape
        x_flat = x.reshape(b * T, self.emb_dim)
        probs, indices = route(self.gate(x_flat), self.num_experts_per_tok)  # (N, k)
        out = torch.zeros_like(x_flat)

        for e in range(self.num_experts):
            hit = indices == e  # (N, k), at most one True per row
            token_idx = hit.any(dim=-1).nonzero().squeeze(-1)
            if token_idx.numel() == 0:
                continue
            xe = x_flat[token_idx]
            expert_out = self.fc3[e](nn.functional.silu(self.fc1[e](xe)) * self.fc2[e](xe))
            weight = (probs * hit).sum(dim=-1)[token_idx]
            out.index_add_(0, token_idx, expert_out * weight[:, None])

        return out.reshape(b, T, self.emb_dim)


# ---------------------------------------------------------------------------
# TODO 1: a Llama 3 transformer block
# ---------------------------------------------------------------------------


class LlamaBlock(nn.Module):
    """One Llama 3 transformer block, built from the given parts.

    Required attribute names (the tests copy weights from
    llms_from_scratch.llama3.TransformerBlock):
        self.att: GroupedQueryAttention(d_in=emb_dim, d_out=emb_dim,
            num_heads=cfg["n_heads"], num_kv_groups=cfg["n_kv_groups"], dtype=cfg["dtype"])
        self.ff: FeedForward(cfg)
        self.norm1, self.norm2: nn.RMSNorm(emb_dim, eps=1e-5, dtype=cfg["dtype"])

    forward(x, mask, cos, sin):
        x: (batch, num_tokens, emb_dim)
        mask: bool tensor, True above the diagonal, passed straight to self.att
        cos, sin: RoPE tables, also passed straight to self.att
        returns (batch, num_tokens, emb_dim)

    Hint: pre-norm with two residual connections. Normalize, attend, add the
    input back; then normalize, feed forward, add back. There is no dropout.
    """

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        raise NotImplementedError("TODO")

    def forward(self, x: torch.Tensor, mask: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO")


# ---------------------------------------------------------------------------
# TODO 2: KV cache size
# ---------------------------------------------------------------------------


def kv_cache_bytes(cfg: dict[str, Any], batch_size: int, seq_len: int, bytes_per_elem: int) -> int:
    """Return how many bytes the KV cache needs for seq_len tokens.

    cfg has "emb_dim", "n_heads", "n_kv_groups" and "n_layers". Each layer
    stores one key and one value per token for each of the n_kv_groups KV
    heads, each of size head_dim = emb_dim // n_heads.

    Hint: with GQA the cache scales with n_kv_groups, not n_heads. Setting
    n_kv_groups = n_heads gives plain multi-head attention.
    """
    raise NotImplementedError("TODO")


# ---------------------------------------------------------------------------
# TODO 3: upcycle a dense feed-forward into a mixture of experts
# ---------------------------------------------------------------------------


def upcycle_to_moe(ff: FeedForward, num_experts: int, num_experts_per_tok: int) -> MoEFeedForward:
    """Build a MoEFeedForward where every expert starts as a copy of `ff`.

    ff is a llama3.FeedForward (fc1, fc2: emb_dim -> hidden_dim, fc3: back).
    Read emb_dim and hidden_dim from ff.fc1, build the MoEFeedForward, and copy
    ff's fc1, fc2 and fc3 weights into every expert. Leave the gate random.

    Since all experts are equal and the routing weights of the chosen experts
    sum to 1, the MoE gives the same output as ff, whatever the router picks.

    Hint: copy with torch.no_grad() and weight.copy_(...) so each expert keeps
    its own tensors. Do not put the same nn.Linear object in several slots.
    """
    raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import pytest
from llms_from_scratch import llama3
from llms_from_scratch.llama3 import compute_rope_params


CFG = {"vocab_size": 50, "context_length": 16, "emb_dim": 16, "n_heads": 4,
       "n_kv_groups": 2, "hidden_dim": 32, "n_layers": 2, "rope_base": 10_000,
       "rope_freq": None, "dtype": torch.float32}

# Llama 3 8B, from https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/07_gpt_to_llama in the book repo
LLAMA3_8B = {"emb_dim": 4096, "n_heads": 32, "n_kv_groups": 8, "n_layers": 32}


def causal_mask(n: int) -> torch.Tensor:
    return torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)


def rope() -> tuple[torch.Tensor, torch.Tensor]:
    return compute_rope_params(head_dim=CFG["emb_dim"] // CFG["n_heads"],
                               context_length=CFG["context_length"])


def test_block_matches_llama3():
    torch.manual_seed(0)
    ref = llama3.TransformerBlock(CFG)
    block = LlamaBlock(CFG)
    assert isinstance(block.norm1, nn.RMSNorm) and isinstance(block.norm2, nn.RMSNorm)
    block.load_state_dict(ref.state_dict())
    with torch.no_grad():
        for p in block.parameters():  # make the norms non-trivial too
            p.add_(0.1 * torch.randn_like(p))
        ref.load_state_dict(block.state_dict())

    cos, sin = rope()
    x = torch.randn(2, 10, CFG["emb_dim"])
    mask = causal_mask(CFG["context_length"])
    out = block(x, mask, cos, sin)
    assert out.shape == x.shape
    assert torch.allclose(out, ref(x, mask, cos, sin), atol=1e-5)


def test_block_is_causal():
    torch.manual_seed(0)
    block = LlamaBlock(CFG)
    cos, sin = rope()
    mask = causal_mask(8)
    x = torch.randn(1, 8, CFG["emb_dim"])
    x2 = x.clone()
    x2[:, 5:] = torch.randn(1, 3, CFG["emb_dim"])
    assert torch.allclose(block(x, mask, cos, sin)[:, :5], block(x2, mask, cos, sin)[:, :5],
                          atol=1e-6)


def test_kv_cache_llama3_8b():
    # 8 KV heads of size 128, 32 layers, bf16, 8192 tokens: exactly 1 GiB
    assert kv_cache_bytes(LLAMA3_8B, batch_size=1, seq_len=8192, bytes_per_elem=2) == 2**30
    mha = dict(LLAMA3_8B, n_kv_groups=LLAMA3_8B["n_heads"])
    assert kv_cache_bytes(mha, batch_size=1, seq_len=8192, bytes_per_elem=2) == 4 * 2**30
    assert kv_cache_bytes(LLAMA3_8B, 3, 100, 4) == 3 * 2 * kv_cache_bytes(LLAMA3_8B, 1, 100, 2)


def test_kv_cache_matches_real_tensors():
    torch.manual_seed(0)
    blocks = [LlamaBlock(CFG) for _ in range(CFG["n_layers"])]
    x = torch.randn(3, 7, CFG["emb_dim"])
    total = 0
    for block in blocks:
        for proj in (block.att.W_key, block.att.W_value):
            kv = proj(x)
            total += kv.numel() * kv.element_size()
    assert kv_cache_bytes(CFG, batch_size=3, seq_len=7, bytes_per_elem=4) == total


@pytest.mark.parametrize("num_experts, k", [(1, 1), (4, 1), (4, 2), (3, 3)])
def test_upcycled_moe_equals_dense(num_experts, k):
    torch.manual_seed(0)
    ff = FeedForward(CFG)
    moe = upcycle_to_moe(ff, num_experts, k)
    assert isinstance(moe, MoEFeedForward)
    assert len(moe.fc1) == num_experts and moe.num_experts_per_tok == k

    # Every expert is a separate copy of the dense weights.
    n_dense = sum(p.numel() for p in ff.parameters())
    n_gate = CFG["emb_dim"] * num_experts
    assert sum(p.numel() for p in moe.parameters()) == num_experts * n_dense + n_gate

    x = torch.randn(2, 5, CFG["emb_dim"])
    with torch.no_grad():
        moe.gate.weight.normal_()  # the router choice must not matter
        assert torch.allclose(moe(x), ff(x), atol=1e-5)


def test_upcycled_experts_are_independent():
    torch.manual_seed(0)
    ff = FeedForward(CFG)
    moe = upcycle_to_moe(ff, num_experts=2, num_experts_per_tok=1)
    with torch.no_grad():
        moe.fc1[0].weight.zero_()
    assert torch.equal(moe.fc1[1].weight, ff.fc1.weight)
    assert ff.fc1.weight.abs().sum() > 0


def test_block_with_moe_equals_dense_block():
    torch.manual_seed(0)
    dense = LlamaBlock(CFG)
    sparse = LlamaBlock(CFG)
    sparse.load_state_dict(dense.state_dict())
    sparse.ff = upcycle_to_moe(dense.ff, num_experts=4, num_experts_per_tok=2)

    cos, sin = rope()
    mask = causal_mask(CFG["context_length"])
    x = torch.randn(2, 9, CFG["emb_dim"])
    with torch.no_grad():
        assert torch.allclose(sparse(x, mask, cos, sin), dense(x, mask, cos, sin), atol=1e-5)
