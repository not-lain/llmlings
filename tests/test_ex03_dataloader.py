import pytest
import tiktoken
import torch


@pytest.fixture
def ex(load):
    return load("ex03_dataloader")


@pytest.fixture(scope="module")
def gpt2():
    return tiktoken.get_encoding("gpt2")


def test_task1_matches_tiktoken(ex, gpt2):
    text = "Hello, do you like tea? <|endoftext|> In the sunlit terraces of someunknownPlace."
    ids = ex.gpt2_encode(text)
    assert ids == gpt2.encode(text, allowed_special={"<|endoftext|>"})
    assert ids.count(50256) == 1
    assert gpt2.decode(ids) == text


def test_task1_verdict_length(ex, verdict_text):
    assert len(ex.gpt2_encode(verdict_text)) == 5145


def test_task2_small_example(ex):
    windows = ex.sliding_windows(list(range(10)), max_length=4, stride=3)
    assert windows == [
        ([0, 1, 2, 3], [1, 2, 3, 4]),
        ([3, 4, 5, 6], [4, 5, 6, 7]),
    ]


@pytest.mark.parametrize("n, max_length, stride", [(10, 4, 1), (10, 4, 4), (37, 5, 2), (5, 5, 1)])
def test_task2_count_and_shift(ex, n, max_length, stride):
    ids = list(range(100, 100 + n))
    windows = ex.sliding_windows(ids, max_length, stride)
    assert len(windows) == len(range(0, n - max_length, stride))
    for k, (x, y) in enumerate(windows):
        assert len(x) == len(y) == max_length
        assert x[0] == ids[k * stride]
        assert x[1:] == y[:-1]


def test_task3_matches_reference(ex, gpt2, verdict_text):
    from llms_from_scratch.ch02 import GPTDatasetV1 as RefDataset

    ref = RefDataset(verdict_text, gpt2, max_length=8, stride=5)
    ds = ex.GPTDatasetV1(verdict_text, gpt2, max_length=8, stride=5)
    assert len(ds) == len(ref)
    for idx in [0, 1, len(ref) // 2, len(ref) - 1]:
        x, y = ds[idx]
        rx, ry = ref[idx]
        assert torch.equal(x, rx) and torch.equal(y, ry)
    assert torch.equal(torch.stack(ds.input_ids), torch.stack(ref.input_ids))
    assert torch.equal(torch.stack(ds.target_ids), torch.stack(ref.target_ids))


def test_task3_target_is_shifted_input(ex, gpt2, verdict_text):
    ds = ex.GPTDatasetV1(verdict_text, gpt2, max_length=4, stride=4)
    x, y = ds[0]
    assert x.dtype == torch.long
    assert torch.equal(x[1:], y[:-1])
    # With stride == max_length, consecutive inputs do not overlap.
    assert torch.equal(ds[1][0][0], ds[0][1][-1])


def test_task4_matches_reference_batches(ex, verdict_text):
    from llms_from_scratch.ch02 import create_dataloader_v1 as ref_loader

    kwargs = dict(batch_size=8, max_length=4, stride=4, shuffle=False)
    got = list(ex.create_dataloader_v1(verdict_text, **kwargs))
    ref = list(ref_loader(verdict_text, **kwargs))
    assert len(got) == len(ref)
    for (x, y), (rx, ry) in zip(got, ref):
        assert x.shape == (8, 4)
        assert torch.equal(x, rx) and torch.equal(y, ry)


def test_task4_first_batch_from_book(ex, verdict_text):
    loader = ex.create_dataloader_v1(verdict_text, batch_size=1, max_length=4,
                                     stride=1, shuffle=False)
    x, y = next(iter(loader))
    assert x.tolist() == [[40, 367, 2885, 1464]]
    assert y.tolist() == [[367, 2885, 1464, 1807]]


def test_task4_drop_last(ex, verdict_text):
    n_samples = len(range(0, 5145 - 16, 16))
    keep = ex.create_dataloader_v1(verdict_text, batch_size=7, max_length=16,
                                   stride=16, shuffle=False, drop_last=False)
    drop = ex.create_dataloader_v1(verdict_text, batch_size=7, max_length=16,
                                   stride=16, shuffle=False, drop_last=True)
    assert len(keep) == -(-n_samples // 7)
    assert len(drop) == n_samples // 7
