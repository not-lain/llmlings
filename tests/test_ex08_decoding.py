import pytest
import torch

from llms_from_scratch import ch05
from llms_from_scratch.ch04 import GPTModel

CFG = {"vocab_size": 50, "context_length": 8, "emb_dim": 16, "n_heads": 2,
       "n_layers": 2, "drop_rate": 0.0, "qkv_bias": False}


class FixedLogits(torch.nn.Module):
    """Returns the same next-token logits at every position."""

    def __init__(self, logits):
        super().__init__()
        self.logits = torch.as_tensor(logits, dtype=torch.float)

    def forward(self, idx):
        return self.logits.expand(idx.shape[0], idx.shape[1], -1).clone()


@pytest.fixture
def ex(load):
    return load("ex08_decoding")


@pytest.fixture
def model():
    torch.manual_seed(0)
    return GPTModel(CFG).eval()


def test_task1_temperature_one_is_softmax(ex):
    logits = torch.tensor([[4.51, 0.89, -1.90, 6.75, 1.63]])
    assert torch.allclose(ex.softmax_with_temperature(logits, 1.0), torch.softmax(logits, dim=-1))


def test_task1_sharpens_and_flattens(ex):
    logits = torch.tensor([4.51, 0.89, -1.90, 6.75, 1.63, -1.62, -1.89, 6.28, 1.79])
    cold = ex.softmax_with_temperature(logits, 0.1)
    hot = ex.softmax_with_temperature(logits, 5.0)
    base = torch.softmax(logits, dim=-1)
    assert torch.allclose(cold.sum(), torch.tensor(1.0)) and torch.allclose(hot.sum(), torch.tensor(1.0))
    assert cold.max() > base.max() > hot.max()
    assert cold.argmax() == hot.argmax() == base.argmax()


def test_task2_book_example(ex):
    logits = torch.tensor([[4.51, 0.89, -1.90, 6.75, 1.63, -1.62, -1.89, 6.28, 1.79]])
    inf = float("-inf")
    expected = torch.tensor([[4.51, inf, inf, 6.75, inf, inf, inf, 6.28, inf]])
    out = ex.top_k_filter(logits, 3)
    assert torch.equal(out, expected)
    assert logits[0, 1] == 0.89  # input unchanged


def test_task2_batched_rows_are_independent(ex):
    torch.manual_seed(0)
    logits = torch.randn(4, 20)
    out = ex.top_k_filter(logits, 5)
    for row, filtered in zip(logits, out):
        keep = set(torch.topk(row, 5).indices.tolist())
        assert set(torch.isfinite(filtered).nonzero().flatten().tolist()) == keep


def test_task3_greedy_matches_reference(ex, model):
    idx = torch.tensor([[1, 2, 3], [4, 5, 6]])
    out = ex.generate(model, idx, max_new_tokens=10, context_size=8)
    assert out.shape == (2, 13)
    assert torch.equal(out, ch05.generate(model, idx, 10, 8))


def test_task3_greedy_top_k_matches_reference(ex, model):
    idx = torch.tensor([[1, 2, 3]])
    out = ex.generate(model, idx, 6, 8, temperature=0.0, top_k=3)
    assert torch.equal(out, ch05.generate(model, idx, 6, 8, temperature=0.0, top_k=3))


@pytest.mark.parametrize("temperature,top_k", [(1.0, None), (1.5, 5), (0.7, 2)])
def test_task3_seeded_sampling_matches_reference(ex, model, temperature, top_k):
    idx = torch.tensor([[1, 2, 3]])
    torch.manual_seed(42)
    out = ex.generate(model, idx, 12, 8, temperature=temperature, top_k=top_k)
    torch.manual_seed(42)
    expected = ch05.generate(model, idx, 12, 8, temperature=temperature, top_k=top_k)
    assert torch.equal(out, expected)


def test_task3_top_k_never_picks_outside(ex):
    logits = torch.tensor([0.0, 3.0, -1.0, 2.5, 2.0, 1.0, 0.5])
    torch.manual_seed(0)
    out = ex.generate(FixedLogits(logits), torch.zeros(1, 1, dtype=torch.long),
                      max_new_tokens=300, context_size=4, temperature=10.0, top_k=3)
    picked = set(out[0, 1:].tolist())
    assert picked <= {1, 3, 4}
    assert len(picked) == 3  # a high temperature should reach all three


def test_task3_eos_stops_early(ex):
    logits = torch.zeros(10)
    logits[7] = 5.0
    idx = torch.tensor([[1, 2]])
    out = ex.generate(FixedLogits(logits), idx, max_new_tokens=5, context_size=4, eos_id=7)
    assert torch.equal(out, idx)
    out = ex.generate(FixedLogits(logits), idx, max_new_tokens=5, context_size=4, eos_id=3)
    assert out.tolist() == [[1, 2, 7, 7, 7, 7, 7]]


def test_task3_eos_after_some_tokens(ex, model):
    idx = torch.tensor([[1, 2, 3]])
    full = ch05.generate(model, idx, 8, 8)
    eos = full[0, 6].item()
    first = (full[0, 3:] == eos).nonzero()[0].item() + 3
    out = ex.generate(model, idx, 8, 8, eos_id=eos)
    assert torch.equal(out, full[:, :first])
