"""Data loading 3: GPTDatasetV1

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch02/01_main-chapter-code/ch02.ipynb (sections 2.5 and 2.6).

The code under "Given" comes from the earlier exercises in this topic, already
solved, so this file works on its own.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/03_data_loading/dataloader3.py`.
"""


import tiktoken
import torch
from torch.utils.data import DataLoader, Dataset


# ---------------------------------------------------------------------------
# Given: solved in earlier exercises
# ---------------------------------------------------------------------------


def sliding_windows(token_ids: list[int], max_length: int, stride: int) -> list[tuple[list[int], list[int]]]:
    return [(token_ids[i:i + max_length], token_ids[i + 1:i + max_length + 1])
            for i in range(0, len(token_ids) - max_length, stride)]


# ---------------------------------------------------------------------------
# TODO: GPTDatasetV1
# ---------------------------------------------------------------------------


class GPTDatasetV1(Dataset):
    """A torch Dataset of sliding-window samples.

    Required attribute names:
        self.input_ids: list of LongTensors of shape (max_length,)
        self.target_ids: list of LongTensors of shape (max_length,)

    __init__ encodes `txt` with `tokenizer` (allowing "<|endoftext|>"),
    then builds the windows. __getitem__(idx) returns
    (input_ids[idx], target_ids[idx]).

    Hint: reuse sliding_windows and wrap each chunk in torch.tensor.
    """

    def __init__(self, txt: str, tokenizer: tiktoken.Encoding, max_length: int, stride: int) -> None:
        raise NotImplementedError("TODO")

    def __len__(self) -> int:
        raise NotImplementedError("TODO")

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import pytest


@pytest.fixture(scope="module")
def gpt2() -> tiktoken.Encoding:
    return tiktoken.get_encoding("gpt2")


def test_matches_reference(gpt2, verdict_text):
    from llms_from_scratch.ch02 import GPTDatasetV1 as RefDataset

    ref = RefDataset(verdict_text, gpt2, max_length=8, stride=5)
    ds = GPTDatasetV1(verdict_text, gpt2, max_length=8, stride=5)
    assert len(ds) == len(ref)
    for idx in [0, 1, len(ref) // 2, len(ref) - 1]:
        x, y = ds[idx]
        rx, ry = ref[idx]
        assert torch.equal(x, rx) and torch.equal(y, ry)
    assert torch.equal(torch.stack(ds.input_ids), torch.stack(ref.input_ids))
    assert torch.equal(torch.stack(ds.target_ids), torch.stack(ref.target_ids))


def test_target_is_shifted_input(gpt2, verdict_text):
    ds = GPTDatasetV1(verdict_text, gpt2, max_length=4, stride=4)
    x, y = ds[0]
    assert x.dtype == torch.long
    assert torch.equal(x[1:], y[:-1])
    # With stride == max_length, consecutive inputs do not overlap.
    assert torch.equal(ds[1][0][0], ds[0][1][-1])
