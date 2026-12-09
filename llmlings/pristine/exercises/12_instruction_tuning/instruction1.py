"""Instruction finetuning 1: Alpaca-style prompt formatting

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch07/01_main-chapter-code/ch07.ipynb (sections 7.2 to 7.4) and exercise 7.2 in https://github.com/rasbt/LLMs-from-scratch/blob/main/ch07/01_main-chapter-code/exercise-solutions.ipynb.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/12_instruction_tuning/instruction1.py`.
"""


import torch
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# TODO: Alpaca-style prompt formatting
# ---------------------------------------------------------------------------


def format_input(entry: dict[str, str]) -> str:
    """Format the instruction (and optional input) of an entry as an Alpaca prompt.

    Args:
        entry: dict with keys "instruction", "input" and "output".

    Returns:
        A string of the form

            Below is an instruction that describes a task. Write a response that
            appropriately completes the request.

            ### Instruction:
            {instruction}

            ### Input:
            {input}

        where the first paragraph is a single line, and sections are separated
        by "\\n\\n". The "### Input:" section is left out entirely when
        entry["input"] is empty. The response is NOT included.

    Hint: build the instruction part and the input part separately, then concatenate.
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


@pytest.mark.parametrize("entry", ENTRIES)
def test_format_matches_reference(entry):
    assert format_input(entry) == ch07.format_input(entry)


def test_empty_input_has_no_input_section():
    text = format_input(ENTRIES[1])
    assert "### Input:" not in text
    assert text.endswith("### Instruction:\nName a primary color.")
    assert "### Response:" not in text
