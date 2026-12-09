"""Pretraining 1: loss of one batch

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/01_main-chapter-code/ch05.ipynb (sections 5.1 and 5.2).

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/07_pretraining/pretraining1.py`.
"""


import math
import torch
from torch.utils.data import DataLoader


# ---------------------------------------------------------------------------
# TODO: loss of one batch
# ---------------------------------------------------------------------------


def calc_loss_batch(input_batch: torch.Tensor, target_batch: torch.Tensor, model: torch.nn.Module, device: str | torch.device) -> torch.Tensor:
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


def test_matches_reference(model, loaders):
    inputs, targets = next(iter(loaders[0]))
    loss = calc_loss_batch(inputs, targets, model, "cpu")
    assert loss.ndim == 0 and loss.grad_fn is not None
    assert torch.allclose(loss, ch05.calc_loss_batch(inputs, targets, model, "cpu"))


def test_uniform_logits():
    class Uniform(torch.nn.Module):
        def forward(self, idx):
            return torch.zeros(*idx.shape, 20)

    inputs = torch.randint(0, 20, (3, 5))
    loss = calc_loss_batch(inputs, inputs, Uniform(), "cpu")
    assert math.isclose(loss.item(), math.log(20), rel_tol=1e-6)
