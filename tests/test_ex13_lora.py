import copy

import pytest
import torch

from llms_from_scratch import appendix_e
from llms_from_scratch.ch04 import GPTModel

CFG = {"vocab_size": 60, "context_length": 8, "emb_dim": 12, "n_heads": 3,
       "n_layers": 2, "drop_rate": 0.0, "qkv_bias": True}


@pytest.fixture
def ex(load):
    return load("ex13_lora")


def make_gpt(seed=0):
    torch.manual_seed(seed)
    return GPTModel(CFG).eval()


def test_task1_init_matches_reference(ex):
    torch.manual_seed(0)
    lora = ex.LoRALayer(10, 6, rank=3, alpha=4)
    torch.manual_seed(0)
    ref = appendix_e.LoRALayer(10, 6, rank=3, alpha=4)
    assert isinstance(lora.A, torch.nn.Parameter) and isinstance(lora.B, torch.nn.Parameter)
    assert lora.A.shape == (10, 3) and lora.B.shape == (3, 6)
    assert torch.equal(lora.A, ref.A)
    assert torch.count_nonzero(lora.B) == 0
    assert lora.alpha == 4 and lora.rank == 3


def test_task1_forward_matches_reference(ex):
    lora = ex.LoRALayer(10, 6, rank=3, alpha=4)
    ref = appendix_e.LoRALayer(10, 6, rank=3, alpha=4)
    torch.manual_seed(1)
    with torch.no_grad():
        ref.B.normal_()
    lora.load_state_dict(ref.state_dict())
    x = torch.randn(2, 5, 10)
    out = lora(x)
    assert out.shape == (2, 5, 6)
    assert torch.allclose(out, ref(x))
    assert torch.allclose(out, (4 / 3) * (x @ ref.A @ ref.B), atol=1e-6)


def test_task2_equals_base_when_b_is_zero(ex):
    torch.manual_seed(0)
    linear = torch.nn.Linear(7, 5)
    wrapped = ex.LinearWithLoRA(linear, rank=2, alpha=8)
    assert wrapped.linear is linear
    assert isinstance(wrapped.lora, ex.LoRALayer)
    x = torch.randn(3, 7)
    assert torch.allclose(wrapped(x), linear(x))


def test_task2_matches_reference(ex):
    torch.manual_seed(0)
    linear = torch.nn.Linear(7, 5)
    ref = appendix_e.LinearWithLoRA(copy.deepcopy(linear), rank=2, alpha=8)
    with torch.no_grad():
        ref.lora.B.normal_()
    wrapped = ex.LinearWithLoRA(linear, rank=2, alpha=8)
    wrapped.load_state_dict(ref.state_dict())
    x = torch.randn(3, 7)
    assert not torch.allclose(wrapped(x), linear(x))
    assert torch.allclose(wrapped(x), ref(x))


def test_task3_replaces_all_linear_layers(ex):
    model = make_gpt()
    n_linear = sum(isinstance(m, torch.nn.Linear) for m in model.modules())
    ex.replace_linear_with_lora(model, rank=2, alpha=4)

    wrappers = [m for m in model.modules() if isinstance(m, ex.LinearWithLoRA)]
    assert len(wrappers) == n_linear == 6 * CFG["n_layers"] + 1
    # Every remaining Linear must sit inside a wrapper.
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.Linear):
            assert name.endswith(".linear") or name == "linear"
    assert isinstance(model.out_head, ex.LinearWithLoRA)


def test_task3_matches_reference_model(ex):
    base = make_gpt()
    model, ref = copy.deepcopy(base), copy.deepcopy(base)
    torch.manual_seed(5)
    ex.replace_linear_with_lora(model, rank=2, alpha=4)
    torch.manual_seed(5)
    appendix_e.replace_linear_with_lora(ref, rank=2, alpha=4)

    ref_sd, sd = ref.state_dict(), model.state_dict()
    assert sd.keys() == ref_sd.keys()
    for k in sd:
        assert torch.equal(sd[k], ref_sd[k]), k

    x = torch.randint(0, CFG["vocab_size"], (2, 6))
    with torch.no_grad():
        assert torch.allclose(model(x), base(x), atol=1e-6)
        for m in ref.modules():
            if isinstance(m, appendix_e.LoRALayer):
                m.B.normal_()
        model.load_state_dict(ref.state_dict())
        assert torch.allclose(model(x), ref(x), atol=1e-5)


def test_task4_count_trainable_params(ex):
    lin = torch.nn.Linear(4, 3)
    assert ex.count_trainable_params(lin) == 15
    lin.bias.requires_grad = False
    assert ex.count_trainable_params(lin) == 12


def test_task4_only_lora_trainable(ex):
    model = make_gpt()
    total_before = sum(p.numel() for p in model.parameters())
    rank = 2
    expected = sum(rank * (m.in_features + m.out_features)
                   for m in model.modules() if isinstance(m, torch.nn.Linear))

    out = ex.add_lora(model, rank=rank, alpha=4)
    assert out is model
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable, "LoRA parameters must be trainable"
    assert all(n.endswith(".lora.A") or n.endswith(".lora.B") for n in trainable)
    assert ex.count_trainable_params(model) == expected
    total_after = sum(p.numel() for p in model.parameters())
    assert total_after == total_before + expected

    x = torch.randint(0, CFG["vocab_size"], (2, 6))
    model(x).sum().backward()
    assert model.tok_emb.weight.grad is None
    assert model.out_head.lora.A.grad is not None
