"""Exercise 07: pretraining losses and the training loop.

Read first: LLMs-from-scratch/ch05/01_main-chapter-code/ch05.ipynb (sections 5.1 and 5.2).

Run the tests: uv run pytest tests/test_ex07_pretraining.py
"""

import math

import torch


# ---------------------------------------------------------------------------
# Task 1: loss of one batch
# ---------------------------------------------------------------------------
def calc_loss_batch(input_batch, target_batch, model, device):
    """Mean next-token cross-entropy loss of one batch.

    Args:
        input_batch, target_batch: LongTensors of shape (batch, num_tokens).
        model: maps (batch, num_tokens) ids to (batch, num_tokens, vocab) logits.
        device: torch.device or string; move both batches there first.

    Returns:
        A scalar tensor that still has a grad_fn (so .backward() works).

    Hint: torch.nn.functional.cross_entropy wants (N, vocab) logits and (N,)
    targets, so flatten(0, 1) the logits and flatten() the targets.
    """
    raise NotImplementedError("TODO: Task 1")


# ---------------------------------------------------------------------------
# Task 2: average loss over a data loader
# ---------------------------------------------------------------------------
def calc_loss_loader(data_loader, model, device, num_batches=None):
    """Average calc_loss_batch over the first `num_batches` batches.

    Args:
        data_loader: yields (input_batch, target_batch) pairs.
        model, device: as in calc_loss_batch.
        num_batches: None means all batches. Values larger than
            len(data_loader) are clipped to len(data_loader).

    Returns:
        A Python float. Return float("nan") for an empty loader.

    Hint: accumulate loss.item() so you do not keep the graphs around.
    """
    raise NotImplementedError("TODO: Task 2")


# ---------------------------------------------------------------------------
# Task 3: perplexity
# ---------------------------------------------------------------------------
def perplexity(loss):
    """Return exp(loss) as a Python float.

    Args:
        loss: a Python float or scalar tensor (mean cross-entropy in nats).

    A perplexity of N means the model is as unsure as a uniform choice among
    N tokens. An untrained model scores close to vocab_size.
    """
    raise NotImplementedError("TODO: Task 3")


# ---------------------------------------------------------------------------
# Task 4: a simple training loop
# ---------------------------------------------------------------------------
def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    """Return (train_loss, val_loss) over `eval_iter` batches each.

    Put the model in eval mode and use torch.no_grad(), then switch back to
    train mode before returning.
    """
    raise NotImplementedError("TODO: Task 4")


def train_model_simple(model, train_loader, val_loader, optimizer, device,
                       num_epochs, eval_freq, eval_iter):
    """Train like the book's train_model_simple, without the text sampling.

    For each epoch: model.train(), then for each batch: zero_grad, compute
    calc_loss_batch, backward, optimizer.step, add input_batch.numel() to
    tokens_seen, and increment global_step (which starts at -1, so the first
    step is 0). Whenever global_step % eval_freq == 0, call evaluate_model
    and record the losses and tokens_seen.

    Returns:
        (train_losses, val_losses, track_tokens_seen): three lists of equal length.

    Hint: the step order matters for matching the reference exactly. Do not
    call any other random functions inside the loop.
    """
    raise NotImplementedError("TODO: Task 4")
