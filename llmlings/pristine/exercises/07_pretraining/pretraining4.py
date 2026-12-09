"""Pretraining 4: a simple training loop

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/01_main-chapter-code/ch05.ipynb (sections 5.1 and 5.2).

The code under "Given" comes from the earlier exercises in this topic, already
solved, so this file works on its own.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/07_pretraining/pretraining4.py`.
"""


import math
import torch
from torch.utils.data import DataLoader


# ---------------------------------------------------------------------------
# Given: solved in earlier exercises
# ---------------------------------------------------------------------------


def calc_loss_batch(input_batch: torch.Tensor, target_batch: torch.Tensor, model: torch.nn.Module, device: str | torch.device) -> torch.Tensor:
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = model(input_batch)
    return torch.nn.functional.cross_entropy(logits.flatten(0, 1), target_batch.flatten())


def calc_loss_loader(data_loader: DataLoader, model: torch.nn.Module, device: str | torch.device, num_batches: int | None = None) -> float:
    if len(data_loader) == 0:
        return float("nan")
    num_batches = len(data_loader) if num_batches is None else min(num_batches, len(data_loader))
    total_loss = 0.0
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i >= num_batches:
            break
        total_loss += calc_loss_batch(input_batch, target_batch, model, device).item()
    return total_loss / num_batches


# ---------------------------------------------------------------------------
# TODO: a simple training loop
# ---------------------------------------------------------------------------


def evaluate_model(model: torch.nn.Module, train_loader: DataLoader, val_loader: DataLoader, device: str | torch.device, eval_iter: int) -> tuple[float, float]:
    """Return (train_loss, val_loss) over `eval_iter` batches each.

    Put the model in eval mode and use torch.no_grad(), then switch back to
    train mode before returning.
    """
    raise NotImplementedError("TODO")


def train_model_simple(model: torch.nn.Module, train_loader: DataLoader, val_loader: DataLoader,
                       optimizer: torch.optim.Optimizer, device: str | torch.device,
                       num_epochs: int, eval_freq: int, eval_iter: int) -> tuple[list[float], list[float], list[int]]:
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
    raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import copy
import pytest
import tiktoken
from llms_from_scratch import ch05
from llms_from_scratch.ch02 import create_dataloader_v1
from llms_from_scratch.ch04 import GPTModel


CFG = {"vocab_size": 50257, "context_length": 16, "emb_dim": 32, "n_heads": 2,
       "n_layers": 1, "drop_rate": 0.0, "qkv_bias": False}


@pytest.fixture
def loaders(verdict_text: str) -> tuple[DataLoader, DataLoader]:
    text = verdict_text[:3000]
    split = int(0.9 * len(text))
    kwargs = dict(batch_size=4, max_length=16, stride=16, shuffle=False, drop_last=True)
    return (create_dataloader_v1(text[:split], **kwargs),
            create_dataloader_v1(text[split:], **kwargs))


@pytest.fixture
def model() -> GPTModel:
    torch.manual_seed(123)
    return GPTModel(CFG)


def test_evaluate_restores_train_mode(model, loaders):
    model.train()
    train_loss, val_loss = evaluate_model(model, *loaders, "cpu", eval_iter=1)
    assert model.training
    assert isinstance(train_loss, float) and isinstance(val_loss, float)


def test_loss_decreases(model, loaders):
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3)
    train_losses, val_losses, tokens = train_model_simple(
        model, *loaders, optimizer, "cpu", num_epochs=1, eval_freq=2, eval_iter=2)
    assert len(train_losses) == len(val_losses) == len(tokens) > 2
    assert tokens == sorted(tokens) and tokens[0] == 4 * 16
    assert train_losses[-1] < train_losses[0] - 0.5


def test_matches_reference(model, loaders, capsys):
    ref_model = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.1)
    ref_opt = torch.optim.AdamW(ref_model.parameters(), lr=5e-4, weight_decay=0.1)

    got = train_model_simple(model, *loaders, opt, "cpu",
                                num_epochs=2, eval_freq=3, eval_iter=2)
    expected = ch05.train_model_simple(ref_model, *loaders, ref_opt, "cpu",
                                       num_epochs=2, eval_freq=3, eval_iter=2,
                                       start_context="Every effort",
                                       tokenizer=tiktoken.get_encoding("gpt2"))
    assert got[2] == expected[2]
    assert torch.allclose(torch.tensor(got[0]), torch.tensor(expected[0]), atol=1e-5)
    assert torch.allclose(torch.tensor(got[1]), torch.tensor(expected[1]), atol=1e-5)
