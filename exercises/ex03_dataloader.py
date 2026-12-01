"""Exercise 03: GPT-2 tokenization and a sliding-window data loader.

Read first: LLMs-from-scratch/ch02/01_main-chapter-code/ch02.ipynb (sections 2.5 and 2.6).

Run the tests: uv run pytest tests/test_ex03_dataloader.py
"""

import tiktoken
import torch
from torch.utils.data import DataLoader, Dataset


# ---------------------------------------------------------------------------
# Task 1: tiktoken's GPT-2 tokenizer
# ---------------------------------------------------------------------------
def gpt2_encode(text):
    """Encode `text` with the GPT-2 BPE tokenizer.

    Args:
        text: a string, possibly containing "<|endoftext|>".

    Returns:
        A list of ints. "<|endoftext|>" must become the single id 50256.

    Hint: tiktoken.get_encoding("gpt2"), and pass
    allowed_special={"<|endoftext|>"} to encode (it raises otherwise).
    """
    raise NotImplementedError("TODO: Task 1")


# ---------------------------------------------------------------------------
# Task 2: sliding windows over a token list
# ---------------------------------------------------------------------------
def sliding_windows(token_ids, max_length, stride):
    """Cut `token_ids` into (input, target) pairs for next-token prediction.

    Args:
        token_ids: a list of ints.
        max_length: number of tokens per input chunk.
        stride: how far the window moves between chunks.

    Returns:
        A list of (input_chunk, target_chunk) tuples of lists. Chunk k starts
        at i = k * stride; input = token_ids[i:i + max_length] and target is
        the same window shifted right by one. Follow the book exactly: the
        start positions are range(0, len(token_ids) - max_length, stride).

    Hint: the target for position j is the token at position j + 1.
    """
    raise NotImplementedError("TODO: Task 2")


# ---------------------------------------------------------------------------
# Task 3: GPTDatasetV1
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

    def __init__(self, txt, tokenizer, max_length, stride):
        raise NotImplementedError("TODO: Task 3")

    def __len__(self):
        raise NotImplementedError("TODO: Task 3")

    def __getitem__(self, idx):
        raise NotImplementedError("TODO: Task 3")


# ---------------------------------------------------------------------------
# Task 4: create_dataloader_v1
# ---------------------------------------------------------------------------
def create_dataloader_v1(txt, batch_size=4, max_length=256, stride=128,
                         shuffle=True, drop_last=True, num_workers=0):
    """Build a DataLoader over GPTDatasetV1 using the GPT-2 tokenizer.

    Returns:
        A torch DataLoader. Each batch is (inputs, targets), both LongTensors
        of shape (batch_size, max_length).

    Hint: pass batch_size, shuffle, drop_last, and num_workers straight
    through to torch.utils.data.DataLoader.
    """
    raise NotImplementedError("TODO: Task 4")
