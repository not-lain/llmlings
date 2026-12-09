"""Decoding 3: generation with temperature, top-k, and an end-of-sequence id

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/01_main-chapter-code/ch05.ipynb (section 5.3).

The code under "Given" comes from the earlier exercises in this topic, already
solved, so this file works on its own.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/08_decoding/decoding3.py`.
"""


import torch


# ---------------------------------------------------------------------------
# Given: solved in earlier exercises
# ---------------------------------------------------------------------------


def softmax_with_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    return torch.softmax(logits / temperature, dim=-1)


def top_k_filter(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    top_logits, _ = torch.topk(logits, top_k)
    threshold = top_logits[:, -1:]
    return torch.where(logits < threshold, torch.tensor(float("-inf"), device=logits.device), logits)


# ---------------------------------------------------------------------------
# TODO: generation with temperature, top-k, and an end-of-sequence id
# ---------------------------------------------------------------------------


def generate(model: torch.nn.Module, idx: torch.Tensor, max_new_tokens: int, context_size: int, temperature: float = 0.0, top_k: int | None = None, eos_id: int | None = None) -> torch.Tensor:
    """Generate up to `max_new_tokens` tokens, like the book's generate().

    Each step:
        1. crop to idx[:, -context_size:] and get the last position's logits
           under torch.no_grad()
        2. if top_k is not None: apply top_k_filter
        3. if temperature > 0: softmax_with_temperature, then
           torch.multinomial(probs, num_samples=1)
           else: greedy argmax (keepdim=True)
        4. if the new token equals eos_id: stop without appending it
        5. append the token to idx

    Args:
        model: maps (batch, t) ids to (batch, t, vocab) logits.
        idx: LongTensor (batch, num_tokens). eos_id only needs to work for batch 1.
        max_new_tokens, context_size: as in generate_text_simple.
        temperature: 0.0 means greedy decoding.
        top_k: None or int.
        eos_id: None or int.

    Returns:
        LongTensor (batch, num_tokens + number of generated tokens).

    Hint: keep the order above (top-k before temperature) so that seeded
    sampling matches the reference exactly.
    """
    raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import pytest
from llms_from_scratch import ch05
from llms_from_scratch.ch04 import GPTModel


CFG = {"vocab_size": 50, "context_length": 8, "emb_dim": 16, "n_heads": 2,
       "n_layers": 2, "drop_rate": 0.0, "qkv_bias": False}


class FixedLogits(torch.nn.Module):
    """Returns the same next-token logits at every position."""

    def __init__(self, logits: torch.Tensor) -> None:
        super().__init__()
        self.logits = torch.as_tensor(logits, dtype=torch.float)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.logits.expand(idx.shape[0], idx.shape[1], -1).clone()


@pytest.fixture
def model() -> GPTModel:
    torch.manual_seed(0)
    return GPTModel(CFG).eval()


def test_greedy_matches_reference(model):
    idx = torch.tensor([[1, 2, 3], [4, 5, 6]])
    out = generate(model, idx, max_new_tokens=10, context_size=8)
    assert out.shape == (2, 13)
    assert torch.equal(out, ch05.generate(model, idx, 10, 8))


def test_greedy_top_k_matches_reference(model):
    idx = torch.tensor([[1, 2, 3]])
    out = generate(model, idx, 6, 8, temperature=0.0, top_k=3)
    assert torch.equal(out, ch05.generate(model, idx, 6, 8, temperature=0.0, top_k=3))


@pytest.mark.parametrize("temperature,top_k", [(1.0, None), (1.5, 5), (0.7, 2)])
def test_seeded_sampling_matches_reference(model, temperature, top_k):
    idx = torch.tensor([[1, 2, 3]])
    torch.manual_seed(42)
    out = generate(model, idx, 12, 8, temperature=temperature, top_k=top_k)
    torch.manual_seed(42)
    expected = ch05.generate(model, idx, 12, 8, temperature=temperature, top_k=top_k)
    assert torch.equal(out, expected)


def test_top_k_never_picks_outside():
    logits = torch.tensor([0.0, 3.0, -1.0, 2.5, 2.0, 1.0, 0.5])
    torch.manual_seed(0)
    out = generate(FixedLogits(logits), torch.zeros(1, 1, dtype=torch.long),
                      max_new_tokens=300, context_size=4, temperature=10.0, top_k=3)
    picked = set(out[0, 1:].tolist())
    assert picked <= {1, 3, 4}
    assert len(picked) == 3  # a high temperature should reach all three


def test_eos_stops_early():
    logits = torch.zeros(10)
    logits[7] = 5.0
    idx = torch.tensor([[1, 2]])
    out = generate(FixedLogits(logits), idx, max_new_tokens=5, context_size=4, eos_id=7)
    assert torch.equal(out, idx)
    out = generate(FixedLogits(logits), idx, max_new_tokens=5, context_size=4, eos_id=3)
    assert out.tolist() == [[1, 2, 7, 7, 7, 7, 7]]


def test_eos_after_some_tokens(model):
    idx = torch.tensor([[1, 2, 3]])
    full = ch05.generate(model, idx, 8, 8)
    eos = full[0, 6].item()
    first = (full[0, 3:] == eos).nonzero()[0].item() + 3
    out = generate(model, idx, 8, 8, eos_id=eos)
    assert torch.equal(out, full[:, :first])
