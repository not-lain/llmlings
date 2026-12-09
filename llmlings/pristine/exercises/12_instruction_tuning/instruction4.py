"""Instruction finetuning 4: (bonus, book exercise 7.2) mask the prompt in the targets

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch07/01_main-chapter-code/ch07.ipynb (sections 7.2 to 7.4) and exercise 7.2 in https://github.com/rasbt/LLMs-from-scratch/blob/main/ch07/01_main-chapter-code/exercise-solutions.ipynb.

The code under "Given" comes from the earlier exercises in this topic, already
solved, so this file works on its own.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/12_instruction_tuning/instruction4.py`.
"""


import torch
from torch.utils.data import Dataset
import tiktoken


# ---------------------------------------------------------------------------
# Given: solved in earlier exercises
# ---------------------------------------------------------------------------


def format_input(entry: dict[str, str]) -> str:
    instruction_text = (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{entry['instruction']}"
    )
    input_text = f"\n\n### Input:\n{entry['input']}" if entry["input"] else ""
    return instruction_text + input_text


class InstructionDataset(Dataset):
    def __init__(self, data: list[dict[str, str]], tokenizer: tiktoken.Encoding) -> None:
        self.data = data
        self.encoded_texts = [
            tokenizer.encode(format_input(entry) + f"\n\n### Response:\n{entry['output']}")
            for entry in data
        ]

    def __getitem__(self, index: int) -> list[int]:
        return self.encoded_texts[index]

    def __len__(self) -> int:
        return len(self.data)


def _pad_and_shift(item: list[int], batch_max_length: int, pad_token_id: int, ignore_index: int) -> tuple[torch.Tensor, torch.Tensor]:
    padded = item + [pad_token_id] * (batch_max_length - len(item))
    inputs = torch.tensor(padded[:-1])
    targets = torch.tensor(padded[1:])
    pad_positions = torch.nonzero(targets == pad_token_id).flatten()
    targets[pad_positions[1:]] = ignore_index
    return inputs, targets


def custom_collate_fn(batch: list[list[int]], pad_token_id: int = 50256, ignore_index: int = -100,
                      allowed_max_length: int | None = None, device: str | torch.device = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    batch_max_length = max(len(item) + 1 for item in batch)
    inputs_lst, targets_lst = [], []
    for item in batch:
        inputs, targets = _pad_and_shift(item, batch_max_length, pad_token_id, ignore_index)
        inputs_lst.append(inputs[:allowed_max_length])
        targets_lst.append(targets[:allowed_max_length])
    return torch.stack(inputs_lst).to(device), torch.stack(targets_lst).to(device)


# ---------------------------------------------------------------------------
# TODO: (bonus, book exercise 7.2) mask the prompt in the targets
# ---------------------------------------------------------------------------


def collate_with_prompt_mask(batch: list[tuple[int, list[int]]], pad_token_id: int = 50256, ignore_index: int = -100,
                             allowed_max_length: int | None = None, device: str | torch.device = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """Like custom_collate_fn, but the loss only covers the response.

    Args:
        batch: list of (prompt_length, token_ids) pairs, where prompt_length is
            len(tokenizer.encode(format_input(entry))), the number of leading
            tokens that belong to the instruction and input.
        pad_token_id, ignore_index, allowed_max_length, device: as in Task 3.

    Returns:
        (inputs, targets) where inputs are exactly as in custom_collate_fn and
        targets are too, except that every target position that predicts a
        prompt token is set to ignore_index.

    Hint: target position j predicts token j + 1, so prompt tokens 1 to
    prompt_length - 1 sit at target positions 0 to prompt_length - 2.
    """
    raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import copy
import pytest
import tiktoken
from llms_from_scratch import ch07


ENTRIES = [
    {"instruction": "Rewrite the sentence in passive voice.",
     "input": "The cat chased the mouse.",
     "output": "The mouse was chased by the cat."},
    {"instruction": "Name a primary color.", "input": "", "output": "Red."},
    {"instruction": "Convert 5 kilometers to meters.", "input": "",
     "output": "5 kilometers is 5000 meters."},
    {"instruction": "Translate to French.", "input": "Good morning",
     "output": "Bonjour"},
]


@pytest.fixture
def tokenizer() -> tiktoken.Encoding:
    return tiktoken.get_encoding("gpt2")


@pytest.mark.parametrize("allowed_max_length", [None, 4])
def test_prompt_mask(allowed_max_length):
    batch = [[0, 1, 2, 3, 4, 5], [6, 7, 8], [9, 10, 11, 12]]
    prompt_lengths = [4, 1, 2]
    inputs, targets = collate_with_prompt_mask(
        list(zip(prompt_lengths, batch)), allowed_max_length=allowed_max_length)
    base_inputs, base_targets = ch07.custom_collate_fn(
        copy.deepcopy(batch), allowed_max_length=allowed_max_length)

    assert torch.equal(inputs, base_inputs)
    for row, p in enumerate(prompt_lengths):
        n_masked = min(p - 1, targets.shape[1])
        assert targets[row, :n_masked].eq(-100).all()
        assert torch.equal(targets[row, n_masked:], base_targets[row, n_masked:])


def test_real_prompt_lengths(tokenizer):
    ds = InstructionDataset(ENTRIES, tokenizer)
    prompt_lengths = [len(tokenizer.encode(format_input(e))) for e in ENTRIES]
    batch = [(p, ds[i]) for i, p in enumerate(prompt_lengths)]
    _, targets = collate_with_prompt_mask(batch)
    for row, (p, ids) in enumerate(batch):
        kept = targets[row][targets[row] != -100].tolist()
        assert kept == ids[p:] + [50256]
