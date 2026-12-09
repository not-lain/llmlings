"""Classification finetuning 1: balance and split the data

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch06/01_main-chapter-code/ch06.ipynb (sections 6.2 to 6.6 and 6.8).

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/11_classification/classification1.py`.
"""


import torch
import torch.nn as nn
import pandas as pd
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# TODO: balance and split the data
# ---------------------------------------------------------------------------


def create_balanced_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Undersample the "ham" rows so there are as many as "spam" rows.

    Args:
        df: DataFrame with columns "Label" ("ham" or "spam") and "Text".

    Returns:
        DataFrame with all spam rows and an equal number of sampled ham rows,
        ham rows first, then spam rows.

    Hint: df[df["Label"] == "ham"].sample(n, random_state=123), then pd.concat.
    Use random_state=123 so the result matches the book.
    """
    raise NotImplementedError("TODO")


def random_split(df: pd.DataFrame, train_frac: float, validation_frac: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Shuffle `df` and split it into train, validation and test parts.

    Args:
        df: DataFrame.
        train_frac: fraction of rows for training.
        validation_frac: fraction of rows for validation. The rest is test.

    Returns:
        (train_df, validation_df, test_df).

    Hint: shuffle with df.sample(frac=1, random_state=123).reset_index(drop=True).
    Split points are int(len(df) * train_frac) and that plus
    int(len(df) * validation_frac).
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


def make_label_df(n_ham: int = 12, n_spam: int = 4) -> pd.DataFrame:
    rows = [{"Label": "ham", "Text": f"ham message {i}"} for i in range(n_ham)]
    rows += [{"Label": "spam", "Text": f"spam message {i}"} for i in range(n_spam)]
    return pd.DataFrame(rows)


def test_balanced_matches_reference():
    df = make_label_df()
    out = create_balanced_dataset(df)
    expected = ch06.create_balanced_dataset(df)
    assert (out["Label"] == "spam").sum() == (out["Label"] == "ham").sum() == 4
    pd.testing.assert_frame_equal(out, expected)


def test_random_split_matches_reference():
    df = make_label_df(20, 10)
    parts = random_split(df, 0.7, 0.1)
    expected = ch06.random_split(df, 0.7, 0.1)
    assert [len(p) for p in parts] == [21, 3, 6]
    for got, exp in zip(parts, expected):
        pd.testing.assert_frame_equal(got, exp)
