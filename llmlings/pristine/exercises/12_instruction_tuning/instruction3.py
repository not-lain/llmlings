"""Instruction finetuning 3: the collate function

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch07/01_main-chapter-code/ch07.ipynb (sections 7.2 to 7.4) and exercise 7.2 in https://github.com/rasbt/LLMs-from-scratch/blob/main/ch07/01_main-chapter-code/exercise-solutions.ipynb.

The code under "Given" comes from the earlier exercises in this topic, already
solved, so this file works on its own.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/12_instruction_tuning/instruction3.py`.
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


# ---------------------------------------------------------------------------
# TODO: the collate function
# ---------------------------------------------------------------------------


def custom_collate_fn(batch: list[list[int]], pad_token_id: int = 50256, ignore_index: int = -100,
                      allowed_max_length: int | None = None, device: str | torch.device = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """Pad a batch of token id lists and build shifted targets.

    For each item:
        1. Append one pad_token_id (it acts as <|endoftext|>).
        2. Pad with pad_token_id to the longest (item length + 1) in the batch.
        3. inputs = padded[:-1], targets = padded[1:].
        4. In targets, keep the first pad_token_id and replace all later
           pad_token_id positions with ignore_index, so the model learns
           to emit one end-of-text token but padding adds no loss.
        5. If allowed_max_length is given, truncate inputs and targets to it.

    Args:
        batch: list of token id lists (do not modify them in place).
        pad_token_id: padding id.
        ignore_index: target value ignored by cross_entropy.
        allowed_max_length: optional maximum sequence length.
        device: device for the returned tensors.

    Returns:
        (inputs, targets), two LongTensors of shape (batch, seq_len).

    Hint: torch.nonzero(targets == pad_token_id) gives the pad positions.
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


BATCHES = [
    [[0, 1, 2, 3, 4], [5, 6], [7, 8, 9]],
    [[10, 11, 12], [13, 14, 15]],
    [[42]],
    [[1, 50256, 2, 3], [4, 5], [6, 7, 8, 9, 10, 11]],
    [[3, 2, 1, 50256], [9]],
]


@pytest.fixture
def tokenizer() -> tiktoken.Encoding:
    return tiktoken.get_encoding("gpt2")


@pytest.mark.parametrize("batch", BATCHES)
@pytest.mark.parametrize("allowed_max_length", [None, 3, 100])
def test_collate_matches_reference(batch, allowed_max_length):
    original = copy.deepcopy(batch)
    inputs, targets = custom_collate_fn(batch, allowed_max_length=allowed_max_length)
    assert batch == original, "the input lists must not be modified"
    exp_inputs, exp_targets = ch07.custom_collate_fn(
        copy.deepcopy(batch), allowed_max_length=allowed_max_length)
    assert inputs.dtype == torch.long and targets.dtype == torch.long
    assert torch.equal(inputs, exp_inputs)
    assert torch.equal(targets, exp_targets)


def test_custom_ids():
    batch = [[1, 2, 3], [4]]
    inputs, targets = custom_collate_fn(batch, pad_token_id=0, ignore_index=-1)
    assert inputs.tolist() == [[1, 2, 3], [4, 0, 0]]
    assert targets.tolist() == [[2, 3, 0], [0, -1, -1]]


def test_real_dataset(tokenizer):
    batch = [InstructionDataset(ENTRIES, tokenizer)[i] for i in range(len(ENTRIES))]
    inputs, targets = custom_collate_fn(batch)
    exp_inputs, exp_targets = ch07.custom_collate_fn(copy.deepcopy(batch))
    assert torch.equal(inputs, exp_inputs)
    assert torch.equal(targets, exp_targets)
