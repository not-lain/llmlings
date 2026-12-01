import copy
import math

import pytest
import tiktoken
import torch

from llms_from_scratch import ch05
from llms_from_scratch.ch02 import create_dataloader_v1
from llms_from_scratch.ch04 import GPTModel

CFG = {"vocab_size": 50257, "context_length": 16, "emb_dim": 32, "n_heads": 2,
       "n_layers": 1, "drop_rate": 0.0, "qkv_bias": False}


@pytest.fixture
def ex(load):
    return load("ex07_pretraining")


@pytest.fixture
def loaders(verdict_text):
    text = verdict_text[:3000]
    split = int(0.9 * len(text))
    kwargs = dict(batch_size=4, max_length=16, stride=16, shuffle=False, drop_last=True)
    return (create_dataloader_v1(text[:split], **kwargs),
            create_dataloader_v1(text[split:], **kwargs))


@pytest.fixture
def model():
    torch.manual_seed(123)
    return GPTModel(CFG)


def test_task1_matches_reference(ex, model, loaders):
    inputs, targets = next(iter(loaders[0]))
    loss = ex.calc_loss_batch(inputs, targets, model, "cpu")
    assert loss.ndim == 0 and loss.grad_fn is not None
    assert torch.allclose(loss, ch05.calc_loss_batch(inputs, targets, model, "cpu"))


def test_task1_uniform_logits(ex):
    class Uniform(torch.nn.Module):
        def forward(self, idx):
            return torch.zeros(*idx.shape, 20)

    inputs = torch.randint(0, 20, (3, 5))
    loss = ex.calc_loss_batch(inputs, inputs, Uniform(), "cpu")
    assert math.isclose(loss.item(), math.log(20), rel_tol=1e-6)


@pytest.mark.parametrize("num_batches", [None, 1, 2, 1000])
def test_task2_matches_reference(ex, model, loaders, num_batches):
    train_loader = loaders[0]
    with torch.no_grad():
        got = ex.calc_loss_loader(train_loader, model, "cpu", num_batches=num_batches)
        expected = ch05.calc_loss_loader(train_loader, model, "cpu", num_batches=num_batches)
    assert isinstance(got, float)
    assert math.isclose(got, expected, rel_tol=1e-6)


def test_task2_empty_loader(ex, model):
    assert math.isnan(ex.calc_loss_loader([], model, "cpu"))


def test_task3_perplexity(ex):
    assert math.isclose(ex.perplexity(math.log(50257)), 50257, rel_tol=1e-9)
    assert math.isclose(ex.perplexity(torch.tensor(0.0)), 1.0)
    assert isinstance(ex.perplexity(torch.tensor(2.0)), float)


def test_task4_evaluate_restores_train_mode(ex, model, loaders):
    model.train()
    train_loss, val_loss = ex.evaluate_model(model, *loaders, "cpu", eval_iter=1)
    assert model.training
    assert isinstance(train_loss, float) and isinstance(val_loss, float)


def test_task4_loss_decreases(ex, model, loaders):
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3)
    train_losses, val_losses, tokens = ex.train_model_simple(
        model, *loaders, optimizer, "cpu", num_epochs=1, eval_freq=2, eval_iter=2)
    assert len(train_losses) == len(val_losses) == len(tokens) > 2
    assert tokens == sorted(tokens) and tokens[0] == 4 * 16
    assert train_losses[-1] < train_losses[0] - 0.5


def test_task4_matches_reference(ex, model, loaders, capsys):
    ref_model = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.1)
    ref_opt = torch.optim.AdamW(ref_model.parameters(), lr=5e-4, weight_decay=0.1)

    got = ex.train_model_simple(model, *loaders, opt, "cpu",
                                num_epochs=2, eval_freq=3, eval_iter=2)
    expected = ch05.train_model_simple(ref_model, *loaders, ref_opt, "cpu",
                                       num_epochs=2, eval_freq=3, eval_iter=2,
                                       start_context="Every effort",
                                       tokenizer=tiktoken.get_encoding("gpt2"))
    assert got[2] == expected[2]
    assert torch.allclose(torch.tensor(got[0]), torch.tensor(expected[0]), atol=1e-5)
    assert torch.allclose(torch.tensor(got[1]), torch.tensor(expected[1]), atol=1e-5)
