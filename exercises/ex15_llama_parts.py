"""Exercise 15: the building blocks that turn GPT into Llama.

Read first: LLMs-from-scratch/ch05/07_gpt_to_llama/README.md,
ch05/07_gpt_to_llama/converting-gpt-to-llama2.ipynb (sections 1.1 to 1.4) and
converting-llama2-to-llama3.ipynb (section on RoPE). The finished code lives in
pkg/llms_from_scratch/llama3.py.

Run the tests: uv run pytest tests/test_ex15_llama_parts.py
"""

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Task 1: RMSNorm
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    """Root mean square normalization (no mean subtraction, no shift).

    Required attribute names (the tests copy weights from torch.nn.RMSNorm):
        self.eps: float
        self.weight: nn.Parameter of shape (emb_dim,), initialized to ones

    forward(x) returns x / sqrt(mean(x**2 over the last dim) + eps) * weight,
    with the same shape and dtype as x.

    Hint: torch.rsqrt is 1 / sqrt. Compute in float32 and cast back with
    .to(x.dtype) so bfloat16 inputs stay accurate.
    """

    def __init__(self, emb_dim, eps=1e-5):
        super().__init__()
        raise NotImplementedError("TODO: Task 1")

    def forward(self, x):
        raise NotImplementedError("TODO: Task 1")


# ---------------------------------------------------------------------------
# Task 2: SiLU
# ---------------------------------------------------------------------------
class SiLU(nn.Module):
    """SiLU (also called swish): x * sigmoid(x).

    Hint: do not call torch.nn.functional.silu here, the tests compare
    against it.
    """

    def forward(self, x):
        raise NotImplementedError("TODO: Task 2")


# ---------------------------------------------------------------------------
# Task 3: SwiGLU feed-forward
# ---------------------------------------------------------------------------
class FeedForward(nn.Module):
    """Llama's gated feed-forward module.

    Args (in cfg): "emb_dim", "hidden_dim", and optionally "dtype".

    Required attribute names (the tests copy weights from llama3.FeedForward):
        self.fc1: nn.Linear(emb_dim, hidden_dim, bias=False)  (gate)
        self.fc2: nn.Linear(emb_dim, hidden_dim, bias=False)  (up)
        self.fc3: nn.Linear(hidden_dim, emb_dim, bias=False)  (down)
        self.silu: SiLU() from Task 2

    forward(x) returns fc3(silu(fc1(x)) * fc2(x)).

    Hint: cfg.get("dtype") lets the dtype key be optional; nn.Linear accepts
    dtype=None.
    """

    def __init__(self, cfg):
        super().__init__()
        raise NotImplementedError("TODO: Task 3")

    def forward(self, x):
        raise NotImplementedError("TODO: Task 3")


# ---------------------------------------------------------------------------
# Task 4: rotary position embeddings (RoPE)
# ---------------------------------------------------------------------------
def compute_rope_params(head_dim, theta_base=10_000, context_length=4096, freq_config=None):
    """Precompute the RoPE cosine and sine tables.

    Args:
        head_dim: even int, the per-head dimension.
        theta_base: the base of the inverse frequencies.
        context_length: number of positions to precompute.
        freq_config: optional Llama 3.1 scaling dict (Task 5 bonus). When it is
            not None, pass inv_freq through scale_inv_freq_llama31.

    Returns:
        (cos, sin), each a float32 tensor of shape (context_length, head_dim).

    Hint: inv_freq[i] = 1 / theta_base ** (2i / head_dim) for
    i = 0 ... head_dim/2 - 1. angles = positions[:, None] * inv_freq[None, :]
    has shape (context_length, head_dim // 2). Duplicate it with
    torch.cat([angles, angles], dim=1) to match the split-halves layout that
    apply_rope uses.
    """
    raise NotImplementedError("TODO: Task 4")


def apply_rope(x, cos, sin):
    """Rotate `x` by its position, split-halves style (as in llama3.py).

    Args:
        x: tensor of shape (batch, num_heads, seq_len, head_dim). Token t of
            the sequence is at position t.
        cos, sin: tables from compute_rope_params, with at least seq_len rows.

    Returns:
        A tensor with the same shape and dtype as x.

    Hint: with x1 = first half and x2 = second half of the last dim,
    rotated = cat(-x2, x1) and the result is x * cos + rotated * sin. Slice the
    tables to seq_len rows and add two leading singleton dims to broadcast.
    """
    raise NotImplementedError("TODO: Task 4")


# ---------------------------------------------------------------------------
# Task 5 (bonus): Llama 3.1 RoPE frequency scaling
# ---------------------------------------------------------------------------
def scale_inv_freq_llama31(inv_freq, freq_config):
    """Stretch low frequencies for longer context, as in Llama 3.1 / 3.2.

    Args:
        inv_freq: tensor of shape (head_dim // 2,).
        freq_config: dict with "factor", "low_freq_factor",
            "high_freq_factor", "original_context_length".

    Returns:
        The adjusted inv_freq, same shape. With L = original_context_length
        and wavelen = 2 * pi / inv_freq:
          - wavelen < L / high_freq_factor (high frequency): unchanged.
          - wavelen > L / low_freq_factor (low frequency): inv_freq / factor.
          - in between: interpolate (1 - s) * inv_freq / factor + s * inv_freq
            with s = (L / wavelen - low_freq_factor)
                     / (high_freq_factor - low_freq_factor).

    Hint: torch.where for each case. Compare with compute_rope_params in
    pkg/llms_from_scratch/llama3.py once you are done.
    """
    raise NotImplementedError("TODO: Task 5")
