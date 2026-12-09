"""Learning rate schedules 3: the full training loop

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/appendix-D/01_main-chapter-code/appendix-D.ipynb (sections D.1 to D.4).

The code under "Given" comes from the earlier exercises in this topic, already
solved, so this file works on its own.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/10_lr_schedules/schedule3.py`.
"""


import math
import torch
from torch.utils.data import DataLoader
from llms_from_scratch.ch05 import calc_loss_batch


# ---------------------------------------------------------------------------
# Given: solved in earlier exercises
# ---------------------------------------------------------------------------


def lr_at(step: int, warmup_steps: int, total_steps: int, peak_lr: float, initial_lr: float = 3e-5, min_lr: float = 1e-6) -> float:
    if step < warmup_steps:
        return initial_lr + step * (peak_lr - initial_lr) / warmup_steps
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return min_lr + (peak_lr - min_lr) * 0.5 * (1 + math.cos(math.pi * progress))


def train_step(model: torch.nn.Module, optimizer: torch.optim.Optimizer, input_batch: torch.Tensor, target_batch: torch.Tensor, lr: float, clip_grad: bool, max_norm: float = 1.0) -> float:
    optimizer.zero_grad()
    for group in optimizer.param_groups:
        group["lr"] = lr
    device = next(model.parameters()).device
    loss = calc_loss_batch(input_batch, target_batch, model, device)
    loss.backward()
    if clip_grad:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
    optimizer.step()
    return loss.item()


# ---------------------------------------------------------------------------
# TODO: the full training loop
# ---------------------------------------------------------------------------


def train_with_schedule(model: torch.nn.Module, train_loader: DataLoader, optimizer: torch.optim.Optimizer, n_epochs: int, warmup_steps: int,
                        initial_lr: float = 3e-5, min_lr: float = 1e-6, max_norm: float = 1.0) -> tuple[list[float], list[float]]:
    """Train like appendix_d.train_model, without evaluation or text sampling.

    peak_lr is the lr the optimizer was created with (optimizer.param_groups[0]["lr"]),
    read once before training. total_steps = len(train_loader) * n_epochs.
    global_step counts batches from 0. Clip gradients when
    global_step >= warmup_steps.

    Returns:
        (losses, lrs): two lists with one float per training step.

    Hint: call model.train() at the start of every epoch, then use lr_at and
    train_step for each batch.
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


def test_matches_reference_train_model(model, verdict_text, capsys):
    loader = create_dataloader_v1(verdict_text[:2000], batch_size=2, max_length=16,
                                  stride=16, shuffle=False, drop_last=True)
    ref_model = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=0.1)
    ref_opt = torch.optim.AdamW(ref_model.parameters(), lr=5e-3, weight_decay=0.1)

    losses, lrs = train_with_schedule(model, loader, opt, n_epochs=2, warmup_steps=4,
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
