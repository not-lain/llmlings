"""Llama parts 5: (bonus) Llama 3.1 RoPE frequency scaling

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/07_gpt_to_llama/README.md, https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/07_gpt_to_llama/converting-gpt-to-llama2.ipynb (sections 1.1 to 1.4) and converting-llama2-to-llama3.ipynb (section on RoPE). The finished code lives in https://github.com/rasbt/LLMs-from-scratch/blob/main/pkg/llms_from_scratch/llama3.py.

The code under "Given" comes from the earlier exercises in this topic, already
solved, so this file works on its own.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/15_llama_parts/llama5.py`.
"""


import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Given: solved in earlier exercises
# ---------------------------------------------------------------------------


def compute_rope_params(
    head_dim: int,
    theta_base: float = 10_000,
    context_length: int = 4096,
    freq_config: dict[str, float] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert head_dim % 2 == 0, "head_dim must be even"
    inv_freq = 1.0 / theta_base ** (torch.arange(0, head_dim, 2).float() / head_dim)
    if freq_config is not None:
        inv_freq = scale_inv_freq_llama31(inv_freq, freq_config)

    positions = torch.arange(context_length, dtype=torch.float32)
    angles = positions[:, None] * inv_freq[None, :]
    angles = torch.cat([angles, angles], dim=1)
    return torch.cos(angles), torch.sin(angles)


# ---------------------------------------------------------------------------
# TODO: (bonus) Llama 3.1 RoPE frequency scaling
# ---------------------------------------------------------------------------


def scale_inv_freq_llama31(inv_freq: torch.Tensor, freq_config: dict[str, float]) -> torch.Tensor:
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
    https://github.com/rasbt/LLMs-from-scratch/blob/main/pkg/llms_from_scratch/llama3.py once you are done.
    """
    raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import pytest


def test_llama31_frequency_scaling():
    from llms_from_scratch.llama3 import LLAMA32_CONFIG_1B, compute_rope_params as ref_compute_rope_params

    freq_config = LLAMA32_CONFIG_1B["rope_freq"]
    cos, sin = compute_rope_params(64, 500_000, 1024, freq_config=freq_config)
    ref_cos, ref_sin = ref_compute_rope_params(64, 500_000, 1024, freq_config=freq_config)
    assert torch.allclose(cos, ref_cos, atol=1e-5)
    assert torch.allclose(sin, ref_sin, atol=1e-5)

    plain_cos, _ = compute_rope_params(64, 500_000, 1024)
    assert not torch.allclose(cos, plain_cos)
