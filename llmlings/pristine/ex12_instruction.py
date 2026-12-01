"""Exercise 12: preparing data for instruction finetuning.

Read first: LLMs-from-scratch/ch07/01_main-chapter-code/ch07.ipynb (sections 7.2 to 7.4)
and exercise 7.2 in ch07/01_main-chapter-code/exercise-solutions.ipynb.

Run the tests: uv run pytest tests/test_ex12_instruction.py
"""

import torch
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# Task 1: Alpaca-style prompt formatting
# ---------------------------------------------------------------------------
def format_input(entry):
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
    raise NotImplementedError("TODO: Task 1")


# ---------------------------------------------------------------------------
# Task 2: a pre-tokenized instruction dataset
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

    def __init__(self, data, tokenizer):
        raise NotImplementedError("TODO: Task 2")

    def __getitem__(self, index):
        raise NotImplementedError("TODO: Task 2")

    def __len__(self):
        raise NotImplementedError("TODO: Task 2")


# ---------------------------------------------------------------------------
# Task 3: the collate function
# ---------------------------------------------------------------------------
def custom_collate_fn(batch, pad_token_id=50256, ignore_index=-100,
                      allowed_max_length=None, device="cpu"):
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
    raise NotImplementedError("TODO: Task 3")


# ---------------------------------------------------------------------------
# Task 4 (bonus, book exercise 7.2): mask the prompt in the targets
# ---------------------------------------------------------------------------
def collate_with_prompt_mask(batch, pad_token_id=50256, ignore_index=-100,
                             allowed_max_length=None, device="cpu"):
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
    raise NotImplementedError("TODO: Task 4")
