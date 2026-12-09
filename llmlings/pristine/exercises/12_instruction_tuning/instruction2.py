"""Instruction finetuning 2: a pre-tokenized instruction dataset

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch07/01_main-chapter-code/ch07.ipynb (sections 7.2 to 7.4) and exercise 7.2 in https://github.com/rasbt/LLMs-from-scratch/blob/main/ch07/01_main-chapter-code/exercise-solutions.ipynb.

The code under "Given" comes from the earlier exercises in this topic, already
solved, so this file works on its own.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/12_instruction_tuning/instruction2.py`.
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


# ---------------------------------------------------------------------------
# TODO: a pre-tokenized instruction dataset
# ---------------------------------------------------------------------------


class InstructionDataset(Dataset):
    """Tokenize prompt plus response for every entry.

    Each full text is format_input(entry) + "\\n\\n### Response:\\n" + entry["output"].

    Args:
        data: list of entry dicts.
        tokenizer: object with .encode(text).

    Required attribute names:
        self.data: the list of entries.
        self.encoded_texts: list of token id lists.

    __getitem__(i) returns the plain list of token ids (not a tensor), because
    padding happens later in the collate function.
    """

    def __init__(self, data: list[dict[str, str]], tokenizer: tiktoken.Encoding) -> None:
        raise NotImplementedError("TODO")

    def __getitem__(self, index: int) -> list[int]:
        raise NotImplementedError("TODO")

    def __len__(self) -> int:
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


def test_dataset_matches_reference(tokenizer):
    ds = InstructionDataset(ENTRIES, tokenizer)
    ref = ch07.InstructionDataset(ENTRIES, tokenizer)
    assert len(ds) == len(ENTRIES)
    assert ds.encoded_texts == ref.encoded_texts
    for i in range(len(ds)):
        assert list(ds[i]) == ref[i]
    decoded = tokenizer.decode(ds[0])
    assert decoded.endswith("\n\n### Response:\nThe mouse was chased by the cat.")
