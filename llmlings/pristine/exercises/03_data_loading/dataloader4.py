"""Data loading 4: create_dataloader_v1

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch02/01_main-chapter-code/ch02.ipynb (sections 2.5 and 2.6).

The code under "Given" comes from the earlier exercises in this topic, already
solved, so this file works on its own.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/03_data_loading/dataloader4.py`.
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


class GPTDatasetV1(Dataset):
    def __init__(self, txt: str, tokenizer: tiktoken.Encoding, max_length: int, stride: int) -> None:
        token_ids = tokenizer.encode(txt, allowed_special={"<|endoftext|>"})
        windows = sliding_windows(token_ids, max_length, stride)
        self.input_ids = [torch.tensor(x) for x, _ in windows]
        self.target_ids = [torch.tensor(y) for _, y in windows]

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.input_ids[idx], self.target_ids[idx]


# ---------------------------------------------------------------------------
# TODO: create_dataloader_v1
# ---------------------------------------------------------------------------


def create_dataloader_v1(txt: str, batch_size: int = 4, max_length: int = 256, stride: int = 128,
                         shuffle: bool = True, drop_last: bool = True, num_workers: int = 0) -> DataLoader:
    """Build a DataLoader over GPTDatasetV1 using the GPT-2 tokenizer.

    Returns:
        A torch DataLoader. Each batch is (inputs, targets), both LongTensors
        of shape (batch_size, max_length).

    Hint: pass batch_size, shuffle, drop_last, and num_workers straight
    through to torch.utils.data.DataLoader.
    """
    raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import pytest


def test_matches_reference_batches(verdict_text):
    from llms_from_scratch.ch02 import create_dataloader_v1 as ref_loader

    kwargs = dict(batch_size=8, max_length=4, stride=4, shuffle=False)
    got = list(create_dataloader_v1(verdict_text, **kwargs))
    ref = list(ref_loader(verdict_text, **kwargs))
    assert len(got) == len(ref)
    for (x, y), (rx, ry) in zip(got, ref):
        assert x.shape == (8, 4)
        assert torch.equal(x, rx) and torch.equal(y, ry)


def test_first_batch_from_book(verdict_text):
    loader = create_dataloader_v1(verdict_text, batch_size=1, max_length=4,
                                     stride=1, shuffle=False)
    x, y = next(iter(loader))
    assert x.tolist() == [[40, 367, 2885, 1464]]
    assert y.tolist() == [[367, 2885, 1464, 1807]]


def test_drop_last(verdict_text):
    n_samples = len(range(0, 5145 - 16, 16))
    keep = create_dataloader_v1(verdict_text, batch_size=7, max_length=16,
                                   stride=16, shuffle=False, drop_last=False)
    drop = create_dataloader_v1(verdict_text, batch_size=7, max_length=16,
                                   stride=16, shuffle=False, drop_last=True)
    assert len(keep) == -(-n_samples // 7)
    assert len(drop) == n_samples // 7
