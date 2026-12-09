"""Learning rate schedules 1: the schedule as a pure function

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/appendix-D/01_main-chapter-code/appendix-D.ipynb (sections D.1 to D.4).

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/10_lr_schedules/schedule1.py`.
"""


import math
import torch
from llms_from_scratch.ch05 import calc_loss_batch


# ---------------------------------------------------------------------------
# TODO: the schedule as a pure function
# ---------------------------------------------------------------------------


def lr_at(step: int, warmup_steps: int, total_steps: int, peak_lr: float, initial_lr: float = 3e-5, min_lr: float = 1e-6) -> float:
    """Learning rate at a 0-based global `step`.

    Warmup (step < warmup_steps): linear from initial_lr, increasing by
        (peak_lr - initial_lr) / warmup_steps per step. So step 0 gives
        initial_lr and step warmup_steps would give peak_lr.
    Cosine decay (step >= warmup_steps):
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        lr = min_lr + (peak_lr - min_lr) * 0.5 * (1 + cos(pi * progress))
        So step warmup_steps gives peak_lr and step total_steps gives min_lr.

    Returns:
        float.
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


SCHED = dict(warmup_steps=10, total_steps=110, peak_lr=1e-3, initial_lr=1e-5, min_lr=1e-6)


def test_warmup():
    assert math.isclose(lr_at(0, **SCHED), 1e-5)
    step_size = (1e-3 - 1e-5) / 10
    assert math.isclose(lr_at(1, **SCHED), 1e-5 + step_size)
    assert math.isclose(lr_at(9, **SCHED), 1e-5 + 9 * step_size)


def test_cosine():
    assert math.isclose(lr_at(10, **SCHED), 1e-3)
    assert math.isclose(lr_at(60, **SCHED), (1e-3 + 1e-6) / 2)
    assert math.isclose(lr_at(110, **SCHED), 1e-6, abs_tol=1e-12)
    quarter = 1e-6 + (1e-3 - 1e-6) * 0.5 * (1 + math.cos(math.pi / 4))
    assert math.isclose(lr_at(35, **SCHED), quarter)


def test_shape_of_schedule():
    lrs = [lr_at(s, **SCHED) for s in range(111)]
    assert lrs[:11] == sorted(lrs[:11])
    assert lrs[10:] == sorted(lrs[10:], reverse=True)
    assert max(lrs) == lrs[10]
