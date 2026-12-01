import importlib.util
from pathlib import Path

import pytest
import torch

MOE_REF_PATH = (Path(__file__).resolve().parents[2] / "LLMs-from-scratch"
                / "ch04" / "07_moe" / "gpt_with_kv_moe.py")
CFG = {"emb_dim": 8, "hidden_dim": 16, "num_experts": 4, "num_experts_per_tok": 2}


@pytest.fixture
def ex(load):
    return load("ex17_moe")


def load_reference_moe():
    spec = importlib.util.spec_from_file_location("gpt_with_kv_moe_ref", MOE_REF_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.MoEFeedForward


def test_task1_param_counts(ex):
    total, active = ex.moe_param_counts(8, 16, num_experts=4, num_experts_per_tok=2)
    assert (total, active) == (4 * 384 + 32, 2 * 384 + 32)
    # A dense SwiGLU layer is the num_experts=1, k=1 special case plus a tiny router.
    assert ex.moe_param_counts(2048, 8192, 1, 1) == (3 * 2048 * 8192 + 2048,) * 2


def test_task2_route(ex):
    torch.manual_seed(0)
    scores = torch.randn(2, 5, 6)
    probs, idx = ex.route(scores, 3)
    assert probs.shape == idx.shape == (2, 5, 3)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(2, 5))
    assert torch.equal(idx, scores.topk(3, dim=-1).indices)
    assert torch.allclose(probs, torch.softmax(scores.topk(3, dim=-1).values, dim=-1))


def test_task2_route_ignores_unselected_logits(ex):
    a = torch.tensor([[3.0, 1.0, -2.0, 0.5]])
    b = torch.tensor([[3.0, 1.0, -9.0, -7.0]])
    assert torch.allclose(ex.route(a, 2)[0], ex.route(b, 2)[0])


def test_task3_matches_reference(ex):
    RefMoE = load_reference_moe()
    torch.manual_seed(0)
    ref = RefMoE(CFG)
    moe = ex.MoEFeedForward(CFG)
    moe.load_state_dict(ref.state_dict())

    x = torch.randn(3, 7, 8)
    out = moe(x)
    assert out.shape == x.shape
    assert torch.allclose(out, ref(x), atol=1e-6)


def test_task3_single_expert_is_swiglu(ex):
    from llms_from_scratch.llama3 import FeedForward

    cfg = {**CFG, "num_experts": 1, "num_experts_per_tok": 1, "dtype": torch.float32}
    torch.manual_seed(0)
    dense = FeedForward(cfg)
    moe = ex.MoEFeedForward(cfg)
    for name in ("fc1", "fc2", "fc3"):
        getattr(moe, name)[0].load_state_dict(getattr(dense, name).state_dict())

    x = torch.randn(2, 5, 8)
    assert torch.allclose(moe(x), dense(x), atol=1e-6)


def test_task3_only_topk_experts_get_gradient(ex):
    torch.manual_seed(0)
    moe = ex.MoEFeedForward(CFG)
    x = torch.randn(1, 1, 8)
    chosen = set(moe.gate(x).topk(2, dim=-1).indices.flatten().tolist())

    moe(x).pow(2).sum().backward()
    for e in range(CFG["num_experts"]):
        grad = moe.fc1[e].weight.grad
        has_grad = grad is not None and grad.abs().sum() > 0
        assert has_grad == (e in chosen), f"expert {e}"
    assert moe.gate.weight.grad is not None
