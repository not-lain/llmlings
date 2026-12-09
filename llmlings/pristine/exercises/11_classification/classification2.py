"""Classification finetuning 2: a padded classification dataset

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch06/01_main-chapter-code/ch06.ipynb (sections 6.2 to 6.6 and 6.8).

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/11_classification/classification2.py`.
"""


import torch
import torch.nn as nn
import pandas as pd
import tiktoken
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# TODO: a padded classification dataset
# ---------------------------------------------------------------------------


class SpamDataset(Dataset):
    """Tokenize texts, truncate them to `max_length` and pad with `pad_token_id`.

    Unlike the book, this takes a DataFrame instead of a CSV path.

    Args:
        data: DataFrame with a "Text" column (str) and a "Label" column (int).
        tokenizer: object with an .encode(text) method (e.g. tiktoken gpt2).
        max_length: if None, use the longest encoded text. Otherwise truncate
            every text to this length.
        pad_token_id: id used for padding (50256 is <|endoftext|>).

    Required attribute names:
        self.data: the DataFrame.
        self.encoded_texts: list of padded token id lists, all of length max_length.
        self.max_length: int.

    __getitem__(i) returns (LongTensor of shape (max_length,), LongTensor scalar label).

    Hint: pad by appending [pad_token_id] * (self.max_length - len(ids)).
    """

    def __init__(self, data: pd.DataFrame, tokenizer: tiktoken.Encoding, max_length: int | None = None, pad_token_id: int = 50256) -> None:
        raise NotImplementedError("TODO")

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError("TODO")

    def __len__(self) -> int:
        raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import pytest
import tiktoken
from torch.utils.data import DataLoader, TensorDataset
from llms_from_scratch import ch06
from llms_from_scratch.ch04 import GPTModel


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


@pytest.mark.parametrize("max_length", [None, 5, 30])
def test_dataset_matches_reference(tokenizer, tmp_path, max_length):
    df = pd.DataFrame({"Text": TEXTS, "Label": [1, 0, 1, 0, 0, 1]})
    csv = tmp_path / "data.csv"
    df.to_csv(csv, index=None)
    ref = ch06.SpamDataset(csv, tokenizer, max_length=max_length)
    ds = SpamDataset(df, tokenizer, max_length=max_length)

    assert len(ds) == len(ref)
    assert ds.max_length == ref.max_length
    assert ds.encoded_texts == ref.encoded_texts
    for i in range(len(ds)):
        x, y = ds[i]
        rx, ry = ref[i]
        assert x.dtype == torch.long and y.dtype == torch.long
        assert torch.equal(x, rx) and torch.equal(y, ry)


def test_pads_with_endoftext(tokenizer):
    df = pd.DataFrame({"Text": ["ok", "a much longer message here"], "Label": [0, 1]})
    ds = SpamDataset(df, tokenizer)
    x, _ = ds[0]
    assert x.shape == (ds.max_length,)
    assert x[1:].eq(50256).all()
