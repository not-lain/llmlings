"""Mixture of experts 3: the MoE feed-forward layer

Read first: LLMs-from-scratch/ch04/07_moe/README.md, then compare ch04/07_moe/gpt_with_kv_ffn.py with ch04/07_moe/gpt_with_kv_moe.py (class MoEFeedForward) and read ch04/07_moe/memory_estimator_moe.py.

The code under "Given" comes from the earlier exercises in this topic, already
solved, so this file works on its own.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/17_moe/moe3.py`.
"""


import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Given: solved in earlier exercises
# ---------------------------------------------------------------------------


def route(scores, k):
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
    ch04/07_moe/gpt_with_kv_moe.py):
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

    def __init__(self, cfg):
        super().__init__()
        raise NotImplementedError("TODO")

    def forward(self, x):
        raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import importlib.util
from pathlib import Path
import pytest


import llms_from_scratch

# pkg/llms_from_scratch/__init__.py -> the LLMs-from-scratch repo root
MOE_REF_PATH = (Path(llms_from_scratch.__file__).resolve().parents[2]
                / "ch04" / "07_moe" / "gpt_with_kv_moe.py")


CFG = {"emb_dim": 8, "hidden_dim": 16, "num_experts": 4, "num_experts_per_tok": 2}


def load_reference_moe():
    spec = importlib.util.spec_from_file_location("gpt_with_kv_moe_ref", MOE_REF_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.MoEFeedForward


def test_matches_reference():
    RefMoE = load_reference_moe()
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
