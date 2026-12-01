"""Exercise 10: learning rate warmup, cosine decay, and gradient clipping.

Read first: LLMs-from-scratch/appendix-D/01_main-chapter-code/appendix-D.ipynb (sections D.1 to D.4).

Run the tests: uv run pytest tests/test_ex10_lr_schedule.py
"""

import math

import torch

from llms_from_scratch.ch05 import calc_loss_batch


# ---------------------------------------------------------------------------
# Task 1: the schedule as a pure function
# ---------------------------------------------------------------------------
def lr_at(step, warmup_steps, total_steps, peak_lr, initial_lr=3e-5, min_lr=1e-6):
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
    raise NotImplementedError("TODO: Task 1")


# ---------------------------------------------------------------------------
# Task 2: one optimizer step with a given lr and optional clipping
# ---------------------------------------------------------------------------
def train_step(model, optimizer, input_batch, target_batch, lr, clip_grad, max_norm=1.0):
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
    raise NotImplementedError("TODO: Task 2")


# ---------------------------------------------------------------------------
# Task 3: the full training loop
# ---------------------------------------------------------------------------
def train_with_schedule(model, train_loader, optimizer, n_epochs, warmup_steps,
                        initial_lr=3e-5, min_lr=1e-6, max_norm=1.0):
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
    raise NotImplementedError("TODO: Task 3")
