"""Classification finetuning 4: last-token loss and accuracy

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch06/01_main-chapter-code/ch06.ipynb (sections 6.2 to 6.6 and 6.8).

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/11_classification/classification4.py`.
"""


import torch
import torch.nn as nn
import pandas as pd
from torch.utils.data import DataLoader, Dataset


# ---------------------------------------------------------------------------
# TODO: last-token loss and accuracy
# ---------------------------------------------------------------------------


def calc_loss_batch(input_batch: torch.Tensor, target_batch: torch.Tensor, model: nn.Module, device: str | torch.device) -> torch.Tensor:
    """Cross-entropy loss using only the logits of the last token.

    Args:
        input_batch: LongTensor (batch, seq_len).
        target_batch: LongTensor (batch,) of class labels.
        model: classifier model returning (batch, seq_len, num_classes).
        device: torch device.

    Returns:
        Scalar loss tensor (keep the graph, it is used for training).

    Hint: model(input_batch)[:, -1, :]. The last token attends to all
    earlier tokens, so it carries the most information.
    """
    raise NotImplementedError("TODO")


def calc_accuracy_loader(data_loader: DataLoader, model: nn.Module, device: str | torch.device, num_batches: int | None = None) -> float:
    """Fraction of correctly classified examples in `data_loader`.

    Args:
        data_loader: yields (input_batch, target_batch).
        model: classifier model.
        device: torch device.
        num_batches: if given, only use the first min(num_batches, len(data_loader)) batches.

    Returns:
        Python float in [0, 1].

    Hint: put the model in eval mode, use torch.no_grad(), argmax of the
    last-token logits is the prediction.
    """
    raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import pytest
import tiktoken
from torch.utils.data import DataLoader, TensorDataset
from llms_from_scratch import ch06
from llms_from_scratch.ch04 import GPTModel


CFG = {"vocab_size": 50257, "context_length": 16, "emb_dim": 8, "n_heads": 2,
       "n_layers": 2, "drop_rate": 0.0, "qkv_bias": False}


def make_classifier(seed: int = 0) -> GPTModel:
    torch.manual_seed(seed)
    model = GPTModel(CFG)
    model.out_head = torch.nn.Linear(CFG["emb_dim"], 2)
    model.eval()
    return model


def test_loss_matches_reference():
    model = make_classifier()
    torch.manual_seed(1)
    x = torch.randint(0, CFG["vocab_size"], (4, 10))
    y = torch.tensor([0, 1, 1, 0])
    loss = calc_loss_batch(x, y, model, "cpu")
    expected = ch06.calc_loss_batch(x, y, model, "cpu")
    assert loss.requires_grad
    assert torch.allclose(loss, expected)


@pytest.mark.parametrize("num_batches", [None, 2, 100])
def test_accuracy_matches_reference(num_batches):
    model = make_classifier()
    torch.manual_seed(2)
    x = torch.randint(0, CFG["vocab_size"], (20, 8))
    y = torch.randint(0, 2, (20,))
    loader = DataLoader(TensorDataset(x, y), batch_size=3)
    acc = calc_accuracy_loader(loader, model, "cpu", num_batches=num_batches)
    expected = ch06.calc_accuracy_loader(loader, model, "cpu", num_batches=num_batches)
    assert acc == pytest.approx(expected)


def test_accuracy_perfect_and_zero():
    model = make_classifier()
    with torch.no_grad():
        model.out_head.weight.zero_()
        model.out_head.bias.copy_(torch.tensor([0.0, 5.0]))
    x = torch.randint(0, CFG["vocab_size"], (6, 4))
    ones = DataLoader(TensorDataset(x, torch.ones(6, dtype=torch.long)), batch_size=4)
    zeros = DataLoader(TensorDataset(x, torch.zeros(6, dtype=torch.long)), batch_size=4)
    assert calc_accuracy_loader(ones, model, "cpu") == 1.0
    assert calc_accuracy_loader(zeros, model, "cpu") == 0.0
