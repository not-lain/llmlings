"""Learning rate schedules 2: one optimizer step with a given lr and optional clipping

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/appendix-D/01_main-chapter-code/appendix-D.ipynb (sections D.1 to D.4).

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/10_lr_schedules/schedule2.py`.
"""


import math
import torch
from llms_from_scratch.ch05 import calc_loss_batch


# ---------------------------------------------------------------------------
# TODO: one optimizer step with a given lr and optional clipping
# ---------------------------------------------------------------------------


def train_step(model: torch.nn.Module, optimizer: torch.optim.Optimizer, input_batch: torch.Tensor, target_batch: torch.Tensor, lr: float, clip_grad: bool, max_norm: float = 1.0) -> float:
    """Run one training step and return the loss as a Python float.

    In this order:
        1. optimizer.zero_grad()
        2. set param_group["lr"] = lr for every param group
        3. loss = calc_loss_batch(input_batch, target_batch, model, device)
           (imported above; use the device of the model's parameters), then backward
        4. if clip_grad: torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        5. optimizer.step()

    Hint: leave the gradients in place after the step (the tests inspect them).
    """
    raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import copy
import pytest
import tiktoken
from llms_from_scratch import appendix_d
from llms_from_scratch.ch02 import create_dataloader_v1
from llms_from_scratch.ch04 import GPTModel


CFG = {"vocab_size": 50257, "context_length": 16, "emb_dim": 16, "n_heads": 2,
       "n_layers": 1, "drop_rate": 0.0, "qkv_bias": False}


@pytest.fixture
def model() -> GPTModel:
    torch.manual_seed(123)
    return GPTModel(CFG)


def grad_norm(model: torch.nn.Module) -> float:
    return torch.norm(torch.stack([p.grad.norm() for p in model.parameters() if p.grad is not None])).item()


def make_big_grad_batch(model: GPTModel) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    with torch.no_grad():
        model.out_head.weight.mul_(100)
    idx = torch.randint(0, CFG["vocab_size"], (2, 16))
    return idx, torch.randint(0, CFG["vocab_size"], (2, 16))


def test_sets_lr_and_returns_loss(model):
    inputs, targets = make_big_grad_batch(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    loss = train_step(model, optimizer, inputs, targets, lr=2.5e-4, clip_grad=False)
    assert isinstance(loss, float) and loss > 0
    assert all(g["lr"] == 2.5e-4 for g in optimizer.param_groups)


def test_no_clip_leaves_large_grads(model):
    inputs, targets = make_big_grad_batch(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    train_step(model, optimizer, inputs, targets, lr=0.0, clip_grad=False)
    assert grad_norm(model) > 5.0


@pytest.mark.parametrize("max_norm", [1.0, 0.3])
def test_clip_caps_grad_norm(model, max_norm):
    inputs, targets = make_big_grad_batch(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    train_step(model, optimizer, inputs, targets, lr=0.0, clip_grad=True, max_norm=max_norm)
    assert grad_norm(model) <= max_norm + 1e-4


def test_updates_weights(model):
    inputs, targets = make_big_grad_batch(model)
    before = copy.deepcopy(model.state_dict())
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    train_step(model, optimizer, inputs, targets, lr=1e-2, clip_grad=True)
    after = model.state_dict()
    assert any(not torch.equal(before[k], after[k]) for k in before)
