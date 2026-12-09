"""Pretraining 2: average loss over a data loader

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/01_main-chapter-code/ch05.ipynb (sections 5.1 and 5.2).

The code under "Given" comes from the earlier exercises in this topic, already
solved, so this file works on its own.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/07_pretraining/pretraining2.py`.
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


# ---------------------------------------------------------------------------
# TODO: average loss over a data loader
# ---------------------------------------------------------------------------


def calc_loss_loader(data_loader: DataLoader, model: torch.nn.Module, device: str | torch.device, num_batches: int | None = None) -> float:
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


@pytest.mark.parametrize("num_batches", [None, 1, 2, 1000])
def test_matches_reference(model, loaders, num_batches):
    train_loader = loaders[0]
    with torch.no_grad():
        got = calc_loss_loader(train_loader, model, "cpu", num_batches=num_batches)
        expected = ch05.calc_loss_loader(train_loader, model, "cpu", num_batches=num_batches)
    assert isinstance(got, float)
    assert math.isclose(got, expected, rel_tol=1e-6)


def test_empty_loader(model):
    assert math.isnan(calc_loss_loader([], model, "cpu"))
