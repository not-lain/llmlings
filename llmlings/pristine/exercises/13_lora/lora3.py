"""LoRA 3: replace every Linear layer, recursively

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/appendix-E/01_main-chapter-code/appendix-E.ipynb (sections E.1 and E.4).

The code under "Given" comes from the earlier exercises in this topic, already
solved, so this file works on its own.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/13_lora/lora3.py`.
"""


import math
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Given: solved in earlier exercises
# ---------------------------------------------------------------------------


class LoRALayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, rank: int, alpha: float) -> None:
        super().__init__()
        self.A = nn.Parameter(torch.empty(in_dim, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(rank, out_dim))
        self.alpha = alpha
        self.rank = rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.alpha / self.rank) * (x @ self.A @ self.B)


class LinearWithLoRA(nn.Module):
    def __init__(self, linear: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        self.linear = linear
        self.lora = LoRALayer(linear.in_features, linear.out_features, rank, alpha)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x) + self.lora(x)


# ---------------------------------------------------------------------------
# TODO: replace every Linear layer, recursively
# ---------------------------------------------------------------------------


def replace_linear_with_lora(model: nn.Module, rank: int, alpha: float) -> None:
    """Replace every nn.Linear inside `model` with LinearWithLoRA, in place.

    Args:
        model: any nn.Module (e.g. llms_from_scratch.ch04.GPTModel).
        rank, alpha: LoRA hyperparameters.

    Returns:
        None.

    Hint: loop over model.named_children(). Replace Linear children with
    setattr(model, name, ...) and recurse into everything else. Visit children
    in that order so the random A inits match the book.
    """
    raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import copy
import pytest
from llms_from_scratch import appendix_e
from llms_from_scratch.ch04 import GPTModel


CFG = {"vocab_size": 60, "context_length": 8, "emb_dim": 12, "n_heads": 3,
       "n_layers": 2, "drop_rate": 0.0, "qkv_bias": True}


def make_gpt(seed: int = 0) -> GPTModel:
    torch.manual_seed(seed)
    return GPTModel(CFG).eval()


def test_replaces_all_linear_layers():
    model = make_gpt()
    n_linear = sum(isinstance(m, torch.nn.Linear) for m in model.modules())
    replace_linear_with_lora(model, rank=2, alpha=4)

    wrappers = [m for m in model.modules() if isinstance(m, LinearWithLoRA)]
    assert len(wrappers) == n_linear == 6 * CFG["n_layers"] + 1
    # Every remaining Linear must sit inside a wrapper.
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.Linear):
            assert name.endswith(".linear") or name == "linear"
    assert isinstance(model.out_head, LinearWithLoRA)


def test_matches_reference_model():
    base = make_gpt()
    model, ref = copy.deepcopy(base), copy.deepcopy(base)
    torch.manual_seed(5)
    replace_linear_with_lora(model, rank=2, alpha=4)
    torch.manual_seed(5)
    appendix_e.replace_linear_with_lora(ref, rank=2, alpha=4)

    ref_sd, sd = ref.state_dict(), model.state_dict()
    assert sd.keys() == ref_sd.keys()
    for k in sd:
        assert torch.equal(sd[k], ref_sd[k]), k

    x = torch.randint(0, CFG["vocab_size"], (2, 6))
    with torch.no_grad():
        assert torch.allclose(model(x), base(x), atol=1e-6)
        for m in ref.modules():
            if isinstance(m, appendix_e.LoRALayer):
                m.B.normal_()
        model.load_state_dict(ref.state_dict())
        assert torch.allclose(model(x), ref(x), atol=1e-5)
