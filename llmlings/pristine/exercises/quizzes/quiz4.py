"""Quiz 4: a LoRA classifier

Read first: nothing new. This quiz mixes topics 11 to 13 (classification
finetuning, instruction finetuning, LoRA). If you get stuck, look back at
classification3.py, classification4.py and lora4.py.

The LoRA layers under "Given" come from topic 13, already solved.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/quizzes/quiz4.py`.
"""


import torch
import torch.nn as nn
from torch.utils.data import DataLoader


# ---------------------------------------------------------------------------
# Given: solved in earlier exercises
# ---------------------------------------------------------------------------


from llms_from_scratch.appendix_e import LinearWithLoRA, replace_linear_with_lora


# ---------------------------------------------------------------------------
# TODO 1: a LoRA-wrapped classifier
# ---------------------------------------------------------------------------


def build_lora_classifier(model: nn.Module, num_classes: int, rank: int, alpha: float) -> nn.Module:
    """Turn a GPTModel into a classifier that trains only LoRA weights and a new head.

    Do it in place and return the model. When you are done:
        - every original parameter is frozen (requires_grad=False)
        - every nn.Linear in the transformer blocks is a LinearWithLoRA
        - model.out_head is a brand-new nn.Linear(emb_dim, num_classes) with a
          bias, NOT wrapped in LoRA, and fully trainable

    So the trainable parameters are exactly the LoRA A and B matrices plus
    out_head.weight and out_head.bias.

    Hint: the order matters. Read emb_dim from model.out_head.in_features,
    freeze, add LoRA everywhere with replace_linear_with_lora, and only then
    swap in the new head (new layers are trainable by default).
    """
    raise NotImplementedError("TODO")


# ---------------------------------------------------------------------------
# TODO 2: one training step on the last token
# ---------------------------------------------------------------------------


def classifier_train_step(model: nn.Module, optimizer: torch.optim.Optimizer, input_batch: torch.Tensor,
                          target_batch: torch.Tensor) -> float:
    """Run one optimizer step and return the loss as a Python float.

    input_batch: (batch, num_tokens) token ids. target_batch: (batch,) class ids.

    Put the model in train mode, zero the gradients, compute the cross-entropy
    of the last token's logits against the labels, backward, and step.

    Hint: model(input_batch)[:, -1, :] has shape (batch, num_classes).
    """
    raise NotImplementedError("TODO")


# ---------------------------------------------------------------------------
# TODO 3: last-token accuracy
# ---------------------------------------------------------------------------


def calc_accuracy_loader(data_loader: DataLoader, model: nn.Module, device: torch.device | str,
                         num_batches: int | None = None) -> float:
    """Return the fraction of examples whose last-token argmax equals the label.

    Use at most num_batches batches (all of them when None, and never more than
    len(data_loader)). Put the model in eval mode and use torch.no_grad().

    Hint: count correct predictions and examples separately, then divide once
    at the end, so a smaller last batch is weighted correctly.
    """
    raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import copy
import pytest
from torch.utils.data import DataLoader, TensorDataset
from llms_from_scratch import ch06
from llms_from_scratch.ch04 import GPTModel


CFG = {"vocab_size": 20, "context_length": 8, "emb_dim": 16, "n_heads": 2,
       "n_layers": 2, "drop_rate": 0.0, "qkv_bias": True}


def make_gpt(seed: int = 0) -> GPTModel:
    torch.manual_seed(seed)
    return GPTModel(CFG)


def make_data(n: int = 32, seed: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    """Label is 1 when the last token id is 10 or more, else 0."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, CFG["vocab_size"], (n, 6), generator=g)
    return x, (x[:, -1] >= 10).long()


def make_classifier(seed: int = 0) -> nn.Module:
    model = build_lora_classifier(make_gpt(seed), num_classes=2, rank=4, alpha=8)
    torch.manual_seed(seed + 1)
    return model


def test_trainable_params_are_lora_and_head():
    model = make_classifier()
    assert isinstance(model.out_head, nn.Linear)
    assert model.out_head.weight.shape == (2, CFG["emb_dim"])
    assert model.out_head.bias is not None

    wrappers = [m for m in model.modules() if isinstance(m, LinearWithLoRA)]
    assert len(wrappers) == 6 * CFG["n_layers"]

    names = [n for n, _ in model.named_parameters()]
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    expected = {n for n in names if ".lora." in n or n.startswith("out_head.")}
    assert trainable == expected
    assert any(".lora.A" in n for n in trainable) and any(".lora.B" in n for n in trainable)


def test_zero_B_matches_base_classifier():
    base = make_gpt()
    model = build_lora_classifier(copy.deepcopy(base), num_classes=2, rank=4, alpha=8)

    # The same classifier without LoRA: the original GPT with the same new head.
    base.out_head = nn.Linear(CFG["emb_dim"], 2)
    base.out_head.load_state_dict(model.out_head.state_dict())

    x, _ = make_data(n=4)
    model.eval(), base.eval()
    with torch.no_grad():
        out = model(x)
        assert out.shape == (4, 6, 2)
        assert torch.allclose(out, base(x), atol=1e-6)


def test_training_updates_only_lora_and_head():
    model = make_classifier()
    frozen = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)

    x, y = make_data()
    losses = [classifier_train_step(model, optimizer, x, y) for _ in range(40)]
    assert all(isinstance(loss, float) for loss in losses)
    assert losses[-1] < losses[0] - 0.2

    for n, p in model.named_parameters():
        if n in frozen:
            assert torch.equal(p, frozen[n]), n
    lora_B = [m.lora.B for m in model.modules() if isinstance(m, LinearWithLoRA)]
    assert any(b.abs().sum() > 0 for b in lora_B)


@pytest.mark.parametrize("num_batches", [None, 1, 2, 10])
def test_accuracy_matches_reference(num_batches):
    model = make_classifier()
    x, y = make_data(n=10)
    loader = DataLoader(TensorDataset(x, y), batch_size=4)  # last batch has 2 examples
    got = calc_accuracy_loader(loader, model, "cpu", num_batches=num_batches)
    expected = ch06.calc_accuracy_loader(loader, model, "cpu", num_batches=num_batches)
    assert got == pytest.approx(expected)


def test_trained_classifier_is_accurate():
    model = make_classifier()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    x, y = make_data(n=64)
    for _ in range(60):
        classifier_train_step(model, optimizer, x, y)
    loader = DataLoader(TensorDataset(x, y), batch_size=16)
    acc = calc_accuracy_loader(loader, model, "cpu")
    assert not model.training
    assert acc >= 0.9
