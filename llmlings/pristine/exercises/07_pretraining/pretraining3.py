"""Pretraining 3: perplexity

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/01_main-chapter-code/ch05.ipynb (sections 5.1 and 5.2).

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/07_pretraining/pretraining3.py`.
"""


import math
import torch


# ---------------------------------------------------------------------------
# TODO: perplexity
# ---------------------------------------------------------------------------


def perplexity(loss: float | torch.Tensor) -> float:
    """Return exp(loss) as a Python float.

    Args:
        loss: a Python float or scalar tensor (mean cross-entropy in nats).

    A perplexity of N means the model is as unsure as a uniform choice among
    N tokens. An untrained model scores close to vocab_size.
    """
    raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import copy
import pytest
import tiktoken
from llms_from_scratch import ch05
from llms_from_scratch.ch02 import create_dataloader_v1
from llms_from_scratch.ch04 import GPTModel


def test_perplexity():
    assert math.isclose(perplexity(math.log(50257)), 50257, rel_tol=1e-9)
    assert math.isclose(perplexity(torch.tensor(0.0)), 1.0)
    assert isinstance(perplexity(torch.tensor(2.0)), float)
