import copy

import pytest
import tiktoken
import torch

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
def ex(load):
    return load("ex12_instruction")


@pytest.fixture
def tokenizer():
    return tiktoken.get_encoding("gpt2")


@pytest.mark.parametrize("entry", ENTRIES)
def test_task1_format_matches_reference(ex, entry):
    assert ex.format_input(entry) == ch07.format_input(entry)


def test_task1_empty_input_has_no_input_section(ex):
    text = ex.format_input(ENTRIES[1])
    assert "### Input:" not in text
    assert text.endswith("### Instruction:\nName a primary color.")
    assert "### Response:" not in text


def test_task2_dataset_matches_reference(ex, tokenizer):
    ds = ex.InstructionDataset(ENTRIES, tokenizer)
    ref = ch07.InstructionDataset(ENTRIES, tokenizer)
    assert len(ds) == len(ENTRIES)
    assert ds.encoded_texts == ref.encoded_texts
    for i in range(len(ds)):
        assert list(ds[i]) == ref[i]
    decoded = tokenizer.decode(ds[0])
    assert decoded.endswith("\n\n### Response:\nThe mouse was chased by the cat.")


@pytest.mark.parametrize("batch", BATCHES)
@pytest.mark.parametrize("allowed_max_length", [None, 3, 100])
def test_task3_collate_matches_reference(ex, batch, allowed_max_length):
    original = copy.deepcopy(batch)
    inputs, targets = ex.custom_collate_fn(batch, allowed_max_length=allowed_max_length)
    assert batch == original, "the input lists must not be modified"
    exp_inputs, exp_targets = ch07.custom_collate_fn(
        copy.deepcopy(batch), allowed_max_length=allowed_max_length)
    assert inputs.dtype == torch.long and targets.dtype == torch.long
    assert torch.equal(inputs, exp_inputs)
    assert torch.equal(targets, exp_targets)


def test_task3_custom_ids(ex):
    batch = [[1, 2, 3], [4]]
    inputs, targets = ex.custom_collate_fn(batch, pad_token_id=0, ignore_index=-1)
    assert inputs.tolist() == [[1, 2, 3], [4, 0, 0]]
    assert targets.tolist() == [[2, 3, 0], [0, -1, -1]]


def test_task3_real_dataset(ex, tokenizer):
    batch = [ex.InstructionDataset(ENTRIES, tokenizer)[i] for i in range(len(ENTRIES))]
    inputs, targets = ex.custom_collate_fn(batch)
    exp_inputs, exp_targets = ch07.custom_collate_fn(copy.deepcopy(batch))
    assert torch.equal(inputs, exp_inputs)
    assert torch.equal(targets, exp_targets)


@pytest.mark.parametrize("allowed_max_length", [None, 4])
def test_task4_prompt_mask(ex, allowed_max_length):
    batch = [[0, 1, 2, 3, 4, 5], [6, 7, 8], [9, 10, 11, 12]]
    prompt_lengths = [4, 1, 2]
    inputs, targets = ex.collate_with_prompt_mask(
        list(zip(prompt_lengths, batch)), allowed_max_length=allowed_max_length)
    base_inputs, base_targets = ch07.custom_collate_fn(
        copy.deepcopy(batch), allowed_max_length=allowed_max_length)

    assert torch.equal(inputs, base_inputs)
    for row, p in enumerate(prompt_lengths):
        n_masked = min(p - 1, targets.shape[1])
        assert targets[row, :n_masked].eq(-100).all()
        assert torch.equal(targets[row, n_masked:], base_targets[row, n_masked:])


def test_task4_real_prompt_lengths(ex, tokenizer):
    ds = ex.InstructionDataset(ENTRIES, tokenizer)
    prompt_lengths = [len(tokenizer.encode(ex.format_input(e))) for e in ENTRIES]
    batch = [(p, ds[i]) for i, p in enumerate(prompt_lengths)]
    _, targets = ex.collate_with_prompt_mask(batch)
    for row, (p, ids) in enumerate(batch):
        kept = targets[row][targets[row] != -100].tolist()
        assert kept == ids[p:] + [50256]
