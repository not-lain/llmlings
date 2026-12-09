"""Classification finetuning 5: classify a single text

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch06/01_main-chapter-code/ch06.ipynb (sections 6.2 to 6.6 and 6.8).

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/11_classification/classification5.py`.
"""


import torch
import torch.nn as nn
import pandas as pd
import tiktoken
from torch.utils.data import Dataset
from llms_from_scratch.ch04 import GPTModel


# ---------------------------------------------------------------------------
# TODO: classify a single text
# ---------------------------------------------------------------------------


def classify_text(text: str, model: GPTModel, tokenizer: tiktoken.Encoding, device: str | torch.device, max_length: int, pad_token_id: int = 50256) -> str:
    """Classify one text as "spam" (label 1) or "not spam" (label 0).

    Args:
        text: input string.
        model: classifier GPTModel.
        tokenizer: tokenizer with .encode.
        device: torch device.
        max_length: pad (or truncate) to this many tokens, like during training.
        pad_token_id: padding id.

    Returns:
        "spam" or "not spam".

    Hint: truncate to min(max_length, model.pos_emb.weight.shape[0]) tokens,
    pad to max_length, add a batch dimension with unsqueeze(0).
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


TEXTS = [
    "You won a free prize, call now!",
    "Are we still meeting for lunch?",
    "URGENT: claim your reward today by texting WIN to 12345",
    "ok",
    "See you tomorrow at the station, don't be late please",
    "Free entry in a weekly competition",
]


@pytest.fixture
def tokenizer() -> tiktoken.Encoding:
    return tiktoken.get_encoding("gpt2")


def make_classifier(seed: int = 0) -> GPTModel:
    torch.manual_seed(seed)
    model = GPTModel(CFG)
    model.out_head = torch.nn.Linear(CFG["emb_dim"], 2)
    model.eval()
    return model


def test_classify_matches_reference(tokenizer):
    model = make_classifier()
    for text in TEXTS:
        for max_length in (4, 12, 16):
            got = classify_text(text, model, tokenizer, "cpu", max_length=max_length)
            exp = ch06.classify_review(text, model, tokenizer, "cpu", max_length=max_length)
            assert got == exp


@pytest.mark.parametrize("bias,label", [([5.0, 0.0], "not spam"), ([0.0, 5.0], "spam")])
def test_label_names(tokenizer, bias, label):
    model = make_classifier()
    with torch.no_grad():
        model.out_head.weight.zero_()
        model.out_head.bias.copy_(torch.tensor(bias))
    assert classify_text("hello", model, tokenizer, "cpu", max_length=8) == label
