"""Classification finetuning 3: turn a GPTModel into a classifier

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch06/01_main-chapter-code/ch06.ipynb (sections 6.2 to 6.6 and 6.8).

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/11_classification/classification3.py`.
"""


import torch
import torch.nn as nn
import pandas as pd
from torch.utils.data import Dataset
from llms_from_scratch.ch04 import GPTModel


# ---------------------------------------------------------------------------
# TODO: turn a GPTModel into a classifier
# ---------------------------------------------------------------------------


def convert_to_classifier(model: GPTModel, num_classes: int) -> GPTModel:
    """Prepare a GPTModel (llms_from_scratch.ch04) for classification finetuning, in place.

    Steps:
        1. Freeze every parameter of the model.
        2. Replace model.out_head with nn.Linear(emb_dim, num_classes) (with bias).
        3. Make the last transformer block (model.trf_blocks[-1]) and
           model.final_norm trainable again.

    Args:
        model: a GPTModel instance.
        num_classes: number of output classes.

    Returns:
        The same model object.

    Hint: emb_dim is model.out_head.in_features. A freshly created nn.Linear
    is trainable by default, so create it after freezing.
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


def test_trainable_params():
    torch.manual_seed(0)
    model = convert_to_classifier(GPTModel(CFG), num_classes=3)
    assert isinstance(model.out_head, torch.nn.Linear)
    assert model.out_head.weight.shape == (3, CFG["emb_dim"])
    assert model.out_head.bias is not None

    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    last = CFG["n_layers"] - 1
    expected = {n for n, _ in model.named_parameters()
                if n.startswith(f"trf_blocks.{last}.")
                or n.startswith("final_norm.")
                or n.startswith("out_head.")}
    assert trainable == expected
    assert not any(n.startswith("trf_blocks.0.") for n in trainable)
    assert "tok_emb.weight" not in trainable

    out = model(torch.randint(0, 100, (2, 5)))
    assert out.shape == (2, 5, 3)
