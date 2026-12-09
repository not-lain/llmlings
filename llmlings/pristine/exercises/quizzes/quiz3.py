"""Quiz 3: train a tiny GPT with a schedule, then sample from it

Read first: nothing new. This quiz mixes topics 07 to 10 (pretraining loss,
decoding, loading weights, learning rate schedules). If you get stuck, look back
at schedule3.py and decoding3.py.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/quizzes/quiz3.py`.
"""


import math
import torch
from llms_from_scratch.ch05 import calc_loss_batch


# ---------------------------------------------------------------------------
# TODO 1: warmup plus cosine decay
# ---------------------------------------------------------------------------


def lr_at(step: int, warmup_steps: int, total_steps: int, peak_lr: float, initial_lr: float = 3e-5,
          min_lr: float = 1e-6) -> float:
    """Return the learning rate for `step` (counting from 0).

    During warmup (step < warmup_steps) the rate climbs in a straight line from
    initial_lr toward peak_lr. After that it follows half a cosine from peak_lr
    (at step == warmup_steps) down to min_lr (at step == total_steps).

    Hint: progress = (step - warmup_steps) / (total_steps - warmup_steps), and
    the cosine part is min_lr + (peak_lr - min_lr) * 0.5 * (1 + cos(pi * progress)).
    """
    raise NotImplementedError("TODO")


# ---------------------------------------------------------------------------
# TODO 2: a training loop with the schedule and gradient clipping
# ---------------------------------------------------------------------------


def train_steps(model: torch.nn.Module, optimizer: torch.optim.Optimizer, input_batch: torch.Tensor,
                target_batch: torch.Tensor, total_steps: int, warmup_steps: int, initial_lr: float = 3e-5,
                min_lr: float = 1e-6, max_norm: float = 1.0) -> tuple[list[float], list[float]]:
    """Train on the same batch for `total_steps` steps.

    Read peak_lr from optimizer.param_groups[0]["lr"] once, before the loop.
    Put the model in train mode. Then for each step (0, 1, ...):
        1. compute lr with lr_at and write it into every optimizer param group
        2. zero_grad, compute the loss with calc_loss_batch, backward
        3. clip the gradient norm to max_norm, but only once step >= warmup_steps
        4. optimizer.step()

    Returns:
        (losses, lrs): two lists of floats, one entry per step.

    Hint: torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm).
    The device is next(model.parameters()).device.
    """
    raise NotImplementedError("TODO")


# ---------------------------------------------------------------------------
# TODO 3: sampling with temperature and top-k
# ---------------------------------------------------------------------------


def generate(model: torch.nn.Module, idx: torch.Tensor, max_new_tokens: int, context_size: int,
             temperature: float = 0.0, top_k: int | None = None) -> torch.Tensor:
    """Append `max_new_tokens` tokens to idx (shape (batch, num_tokens)) and return it.

    Each step: crop idx to the last context_size tokens, run the model under
    torch.no_grad(), and keep only the last position's logits.
        - If top_k is set, replace every logit below the k-th largest with -inf.
        - If temperature > 0, divide by temperature, softmax, and draw one
          token with torch.multinomial.
        - Otherwise pick the argmax (greedy).

    Hint: the tests seed torch and compare with llms_from_scratch.ch05.generate,
    so call torch.multinomial exactly once per step and nothing else random.
    Keep the k-th largest value with shape (batch, 1) so each row uses its own
    threshold.
    """
    raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import pytest
from llms_from_scratch import ch05
from llms_from_scratch.ch04 import GPTModel


CFG = {"vocab_size": 50, "context_length": 8, "emb_dim": 16, "n_heads": 2,
       "n_layers": 1, "drop_rate": 0.0, "qkv_bias": False}


def make_gpt(seed: int = 123) -> GPTModel:
    torch.manual_seed(seed)
    return GPTModel(CFG)


def make_batch() -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    tokens = torch.randint(0, CFG["vocab_size"], (2, CFG["context_length"] + 1))
    return tokens[:, :-1], tokens[:, 1:]


def test_lr_at_key_steps():
    kwargs = dict(warmup_steps=4, total_steps=20, peak_lr=1e-2, initial_lr=1e-4, min_lr=1e-5)
    assert lr_at(0, **kwargs) == pytest.approx(1e-4)
    assert lr_at(2, **kwargs) == pytest.approx(1e-4 + 2 * (1e-2 - 1e-4) / 4)
    assert lr_at(4, **kwargs) == pytest.approx(1e-2)
    assert lr_at(12, **kwargs) == pytest.approx((1e-2 + 1e-5) / 2)
    assert lr_at(20, **kwargs) == pytest.approx(1e-5)
    lrs = [lr_at(s, **kwargs) for s in range(20)]
    assert lrs[:5] == sorted(lrs[:5])
    assert lrs[4:] == sorted(lrs[4:], reverse=True)


def test_train_steps_reduce_loss():
    model = make_gpt()
    x, y = make_batch()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.1)
    losses, lrs = train_steps(model, optimizer, x, y, total_steps=30, warmup_steps=5,
                              initial_lr=1e-4, min_lr=1e-5)
    assert len(losses) == len(lrs) == 30
    assert lrs == pytest.approx([lr_at(s, 5, 30, 1e-2, 1e-4, 1e-5) for s in range(30)])
    assert optimizer.param_groups[0]["lr"] == pytest.approx(lrs[-1])
    assert losses[-1] < losses[0] - 1.0


def param_change(model: torch.nn.Module, before: dict[str, torch.Tensor]) -> float:
    return torch.sqrt(sum(((p.detach() - before[n]) ** 2).sum()
                          for n, p in model.named_parameters())).item()


def test_clips_only_after_warmup():
    x, y = make_batch()

    # warmup_steps=0: the single step is past warmup, so it is clipped.
    # With plain SGD the update is lr * grad, so its size is at most lr * max_norm.
    model = make_gpt()
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    _, lrs = train_steps(model, optimizer, x, y, total_steps=1, warmup_steps=0, max_norm=1e-3)
    assert lrs == [pytest.approx(1.0)]
    assert param_change(model, before) <= 1e-3 * (1 + 1e-4)

    # warmup_steps=1: the single step is a warmup step, so it is not clipped.
    model = make_gpt()
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    _, lrs = train_steps(model, optimizer, x, y, total_steps=1, warmup_steps=1,
                         initial_lr=1.0, max_norm=1e-3)
    assert param_change(model, before) > 1e-2


@pytest.mark.parametrize("temperature, top_k", [(0.0, None), (0.0, 3), (1.0, None),
                                                (0.7, 5), (1.5, 3)])
def test_matches_reference_generate(temperature, top_k):
    model = make_gpt().eval()
    idx = torch.tensor([[1, 2, 3]])  # the reference handles top-k for one row only
    torch.manual_seed(42)
    expected = ch05.generate(model, idx, max_new_tokens=10, context_size=CFG["context_length"],
                             temperature=temperature, top_k=top_k)
    torch.manual_seed(42)
    got = generate(model, idx, max_new_tokens=10, context_size=CFG["context_length"],
                   temperature=temperature, top_k=top_k)
    assert got.shape == (1, 13)
    assert torch.equal(got, expected)


def test_batched_rows():
    model = make_gpt().eval()
    idx = torch.tensor([[1, 2, 3], [4, 5, 6]])
    out = generate(model, idx, max_new_tokens=10, context_size=CFG["context_length"],
                   temperature=1.0, top_k=4)
    assert out.shape == (2, 13)
    assert torch.equal(out[:, :3], idx)
    # Greedy rows are independent: each row matches decoding it on its own.
    greedy = generate(model, idx, 10, CFG["context_length"], top_k=4)
    for row in range(2):
        assert torch.equal(greedy[row], generate(model, idx[row:row + 1], 10,
                                                 CFG["context_length"])[0])


def test_top_k_one_is_greedy():
    model = make_gpt().eval()
    idx = torch.tensor([[7, 8]])
    greedy = generate(model, idx, max_new_tokens=6, context_size=CFG["context_length"])
    sampled = generate(model, idx, max_new_tokens=6, context_size=CFG["context_length"],
                       temperature=2.0, top_k=1)
    assert torch.equal(greedy, sampled)


def test_train_save_load_generate(tmp_path):
    model = make_gpt()
    x, y = make_batch()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    train_steps(model, optimizer, x, y, total_steps=40, warmup_steps=5)
    torch.save(model.state_dict(), tmp_path / "model.pth")

    loaded = make_gpt(seed=999)
    loaded.load_state_dict(torch.load(tmp_path / "model.pth", weights_only=True))
    loaded.eval()
    model.eval()

    # The model memorized the batch: greedy decoding from its first token
    # should reproduce the first row, and the reloaded copy should agree.
    out = generate(loaded, x[:1, :1], max_new_tokens=7, context_size=CFG["context_length"])
    assert torch.equal(out, generate(model, x[:1, :1], 7, CFG["context_length"]))
    assert torch.equal(out[0, 1:], y[0, :7])
