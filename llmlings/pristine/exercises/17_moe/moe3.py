"""Mixture of experts 3: the MoE feed-forward layer

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/07_moe/README.md, then compare https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/07_moe/gpt_with_kv_ffn.py with https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/07_moe/gpt_with_kv_moe.py (class MoEFeedForward) and read https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/07_moe/memory_estimator_moe.py.

The code under "Given" comes from the earlier exercises in this topic, already
solved, so this file works on its own.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/17_moe/moe3.py`.
"""


from typing import Any

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Given: solved in earlier exercises
# ---------------------------------------------------------------------------


def route(scores: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    topk_scores, topk_indices = torch.topk(scores, k, dim=-1)
    return torch.softmax(topk_scores, dim=-1), topk_indices


# ---------------------------------------------------------------------------
# TODO: the MoE feed-forward layer
# ---------------------------------------------------------------------------


class MoEFeedForward(nn.Module):
    """A sparse layer of SwiGLU experts with a linear router.

    Args (in cfg): "emb_dim", "hidden_dim", "num_experts",
    "num_experts_per_tok".

    Required attribute names (the tests copy weights from the reference in
    https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/07_moe/gpt_with_kv_moe.py):
        self.num_experts, self.num_experts_per_tok, self.emb_dim
        self.gate: nn.Linear(emb_dim, num_experts, bias=False)
        self.fc1, self.fc2: nn.ModuleList of num_experts
            nn.Linear(emb_dim, hidden_dim, bias=False)
        self.fc3: nn.ModuleList of num_experts
            nn.Linear(hidden_dim, emb_dim, bias=False)

    forward(x) takes (batch, seq_len, emb_dim) and returns the same shape.
    For each token, out = sum over its top-k experts e of
    prob_e * fc3[e](silu(fc1[e](x)) * fc2[e](x)).

    Hint: flatten to (batch * seq_len, emb_dim). Loop over the experts. For
    expert e, find the tokens that selected it (topk_indices == e), run only
    those tokens through it, and add the weighted result back with
    index_add_. Skipping unselected tokens is what makes MoE cheap, and it
    means unselected experts get no gradient.
    """

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        raise NotImplementedError("TODO")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import pytest


CFG = {"emb_dim": 8, "hidden_dim": 16, "num_experts": 4, "num_experts_per_tok": 2}


# Reference implementation copied from LLMs-from-scratch (Apache License 2.0, Sebastian Raschka):
# https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/07_moe/gpt_with_kv_moe.py
class RefMoEFeedForward(nn.Module):
    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        self.num_experts_per_tok = cfg["num_experts_per_tok"]
        self.num_experts = cfg["num_experts"]
        self.emb_dim = cfg["emb_dim"]

        self.gate = nn.Linear(cfg["emb_dim"], cfg["num_experts"], bias=False)
        self.fc1 = nn.ModuleList(
            [
                nn.Linear(cfg["emb_dim"], cfg["hidden_dim"], bias=False)
                for _ in range(self.num_experts)
            ]
        )
        self.fc2 = nn.ModuleList(
            [
                nn.Linear(cfg["emb_dim"], cfg["hidden_dim"], bias=False)
                for _ in range(self.num_experts)
            ]
        )
        self.fc3 = nn.ModuleList(
            [
                nn.Linear(cfg["hidden_dim"], cfg["emb_dim"], bias=False)
                for _ in range(self.num_experts)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, emb_dim)
        scores = self.gate(x)  # (b, seq_len, num_experts)
        topk_scores, topk_indices = torch.topk(scores, self.num_experts_per_tok, dim=-1)
        topk_probs = torch.softmax(topk_scores, dim=-1)

        batch, seq_len, _ = x.shape
        x_flat = x.reshape(batch * seq_len, -1)
        out_flat = torch.zeros(batch * seq_len, self.emb_dim, device=x.device, dtype=x.dtype)

        topk_indices_flat = topk_indices.reshape(-1, self.num_experts_per_tok)
        topk_probs_flat = topk_probs.reshape(-1, self.num_experts_per_tok)

        unique_experts = torch.unique(topk_indices_flat)

        for expert_id_tensor in unique_experts:
            expert_id = int(expert_id_tensor.item())

            mask = topk_indices_flat == expert_id
            if not mask.any():
                continue

            token_mask = mask.any(dim=-1)
            selected_idx = token_mask.nonzero(as_tuple=False).squeeze(-1)
            if selected_idx.numel() == 0:
                continue

            expert_input = x_flat.index_select(0, selected_idx)
            hidden = torch.nn.functional.silu(self.fc1[expert_id](expert_input)) * self.fc2[
                expert_id
            ](expert_input)
            expert_out = self.fc3[expert_id](hidden)

            mask_selected = mask[selected_idx]
            slot_indices = mask_selected.int().argmax(dim=-1, keepdim=True)
            selected_probs = torch.gather(
                topk_probs_flat.index_select(0, selected_idx), dim=-1, index=slot_indices
            ).squeeze(-1)

            out_flat.index_add_(0, selected_idx, expert_out * selected_probs.unsqueeze(-1))

        return out_flat.reshape(batch, seq_len, self.emb_dim)


def test_matches_reference():
    RefMoE = RefMoEFeedForward
    torch.manual_seed(0)
    ref = RefMoE(CFG)
    moe = MoEFeedForward(CFG)
    moe.load_state_dict(ref.state_dict())

    x = torch.randn(3, 7, 8)
    out = moe(x)
    assert out.shape == x.shape
    assert torch.allclose(out, ref(x), atol=1e-6)


def test_single_expert_is_swiglu():
    from llms_from_scratch.llama3 import FeedForward

    cfg = {**CFG, "num_experts": 1, "num_experts_per_tok": 1, "dtype": torch.float32}
    torch.manual_seed(0)
    dense = FeedForward(cfg)
    moe = MoEFeedForward(cfg)
    for name in ("fc1", "fc2", "fc3"):
        getattr(moe, name)[0].load_state_dict(getattr(dense, name).state_dict())

    x = torch.randn(2, 5, 8)
    assert torch.allclose(moe(x), dense(x), atol=1e-6)


def test_only_topk_experts_get_gradient():
    torch.manual_seed(0)
    moe = MoEFeedForward(CFG)
    x = torch.randn(1, 1, 8)
    chosen = set(moe.gate(x).topk(2, dim=-1).indices.flatten().tolist())

    moe(x).pow(2).sum().backward()
    for e in range(CFG["num_experts"]):
        grad = moe.fc1[e].weight.grad
        has_grad = grad is not None and grad.abs().sum() > 0
        assert has_grad == (e in chosen), f"expert {e}"
    assert moe.gate.weight.grad is not None
