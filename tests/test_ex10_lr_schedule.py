import copy
import math

import pytest
import tiktoken
import torch

from llms_from_scratch import appendix_d
from llms_from_scratch.ch02 import create_dataloader_v1
from llms_from_scratch.ch04 import GPTModel

CFG = {"vocab_size": 50257, "context_length": 16, "emb_dim": 16, "n_heads": 2,
       "n_layers": 1, "drop_rate": 0.0, "qkv_bias": False}
SCHED = dict(warmup_steps=10, total_steps=110, peak_lr=1e-3, initial_lr=1e-5, min_lr=1e-6)


@pytest.fixture
def ex(load):
    return load("ex10_lr_schedule")


@pytest.fixture
def model():
    torch.manual_seed(123)
    return GPTModel(CFG)


def grad_norm(model):
    return torch.norm(torch.stack([p.grad.norm() for p in model.parameters() if p.grad is not None])).item()


def test_task1_warmup(ex):
    assert math.isclose(ex.lr_at(0, **SCHED), 1e-5)
    step_size = (1e-3 - 1e-5) / 10
    assert math.isclose(ex.lr_at(1, **SCHED), 1e-5 + step_size)
    assert math.isclose(ex.lr_at(9, **SCHED), 1e-5 + 9 * step_size)


def test_task1_cosine(ex):
    assert math.isclose(ex.lr_at(10, **SCHED), 1e-3)
    assert math.isclose(ex.lr_at(60, **SCHED), (1e-3 + 1e-6) / 2)
    assert math.isclose(ex.lr_at(110, **SCHED), 1e-6, abs_tol=1e-12)
    quarter = 1e-6 + (1e-3 - 1e-6) * 0.5 * (1 + math.cos(math.pi / 4))
    assert math.isclose(ex.lr_at(35, **SCHED), quarter)


def test_task1_shape_of_schedule(ex):
    lrs = [ex.lr_at(s, **SCHED) for s in range(111)]
    assert lrs[:11] == sorted(lrs[:11])
    assert lrs[10:] == sorted(lrs[10:], reverse=True)
    assert max(lrs) == lrs[10]


def make_big_grad_batch(model):
    torch.manual_seed(0)
    with torch.no_grad():
        model.out_head.weight.mul_(100)
    idx = torch.randint(0, CFG["vocab_size"], (2, 16))
    return idx, torch.randint(0, CFG["vocab_size"], (2, 16))


def test_task2_sets_lr_and_returns_loss(ex, model):
    inputs, targets = make_big_grad_batch(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    loss = ex.train_step(model, optimizer, inputs, targets, lr=2.5e-4, clip_grad=False)
    assert isinstance(loss, float) and loss > 0
    assert all(g["lr"] == 2.5e-4 for g in optimizer.param_groups)


def test_task2_no_clip_leaves_large_grads(ex, model):
    inputs, targets = make_big_grad_batch(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    ex.train_step(model, optimizer, inputs, targets, lr=0.0, clip_grad=False)
    assert grad_norm(model) > 5.0


@pytest.mark.parametrize("max_norm", [1.0, 0.3])
def test_task2_clip_caps_grad_norm(ex, model, max_norm):
    inputs, targets = make_big_grad_batch(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    ex.train_step(model, optimizer, inputs, targets, lr=0.0, clip_grad=True, max_norm=max_norm)
    assert grad_norm(model) <= max_norm + 1e-4


def test_task2_updates_weights(ex, model):
    inputs, targets = make_big_grad_batch(model)
    before = copy.deepcopy(model.state_dict())
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    ex.train_step(model, optimizer, inputs, targets, lr=1e-2, clip_grad=True)
    after = model.state_dict()
    assert any(not torch.equal(before[k], after[k]) for k in before)


def test_task3_matches_reference_train_model(ex, model, verdict_text, capsys):
    loader = create_dataloader_v1(verdict_text[:2000], batch_size=2, max_length=16,
                                  stride=16, shuffle=False, drop_last=True)
    ref_model = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=0.1)
    ref_opt = torch.optim.AdamW(ref_model.parameters(), lr=5e-3, weight_decay=0.1)

    losses, lrs = ex.train_with_schedule(model, loader, opt, n_epochs=2, warmup_steps=4,
                                         initial_lr=1e-4, min_lr=1e-5)
    *_, ref_lrs = appendix_d.train_model(
        ref_model, loader, loader, ref_opt, "cpu", n_epochs=2, eval_freq=1000, eval_iter=1,
        start_context="Every effort", tokenizer=tiktoken.get_encoding("gpt2"),
        warmup_steps=4, initial_lr=1e-4, min_lr=1e-5)

    assert len(losses) == len(lrs) == 2 * len(loader)
    assert lrs == pytest.approx(ref_lrs)
    assert losses[-1] < losses[0]
    ref_sd = ref_model.state_dict()
    for name, value in model.state_dict().items():
        assert torch.allclose(value, ref_sd[name], atol=1e-6), name
