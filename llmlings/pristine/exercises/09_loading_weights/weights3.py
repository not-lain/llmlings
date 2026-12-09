"""Loading weights 3: load the full params dict

Read first: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/01_main-chapter-code/ch05.ipynb (section 5.5).

The code under "Given" comes from the earlier exercises in this topic, already
solved, so this file works on its own.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/09_loading_weights/weights3.py`.
"""


from typing import Any

import numpy as np
import torch
from llms_from_scratch.ch04 import GPTModel


# ---------------------------------------------------------------------------
# Given: solved in earlier exercises
# ---------------------------------------------------------------------------


def assign(left: torch.Tensor, right: np.ndarray) -> torch.nn.Parameter:
    if tuple(left.shape) != tuple(right.shape):
        raise ValueError(f"Shape mismatch. Left: {left.shape}, Right: {right.shape}")
    return torch.nn.Parameter(torch.as_tensor(right, dtype=torch.float32).clone())


def split_qkv(c_attn: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return tuple(np.split(c_attn, 3, axis=-1))


# ---------------------------------------------------------------------------
# TODO: load the full params dict
# ---------------------------------------------------------------------------


def load_weights_into_gpt(gpt: GPTModel, params: dict[str, Any]) -> None:
    """Copy every array in `params` into `gpt` (a llms_from_scratch.ch04.GPTModel).

    The model uses the book's attribute names: tok_emb, pos_emb, trf_blocks[b]
    with att.W_query / W_key / W_value / out_proj, ff.layers[0] / ff.layers[2],
    norm1 / norm2 (scale, shift), final_norm, and out_head. The model is built
    with qkv_bias=True, as GPT-2 has q, k, v biases.

    Use assign() for every parameter, e.g.
        gpt.pos_emb.weight = assign(gpt.pos_emb.weight, params["wpe"])

    Hint: transpose every 2D Linear weight (.T). GPT-2 ties the output head to
    the token embeddings, so out_head.weight gets params["wte"] too.
    """
    raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


import pytest
from llms_from_scratch import ch05
from llms_from_scratch.ch04 import GPTModel


CFG = {"vocab_size": 40, "context_length": 8, "emb_dim": 12, "n_heads": 3,
       "n_layers": 2, "drop_rate": 0.0, "qkv_bias": True}


def fake_gpt2_params(cfg: dict[str, Any], seed: int = 0) -> dict[str, Any]:
    """Random arrays with the shapes of a real GPT-2 checkpoint."""
    rng = np.random.default_rng(seed)
    e = cfg["emb_dim"]

    def r(*shape: int) -> np.ndarray:
        return rng.standard_normal(shape).astype(np.float32)

    def linear(n_in: int, n_out: int) -> dict[str, np.ndarray]:
        return {"w": r(n_in, n_out), "b": r(n_out)}

    def norm() -> dict[str, np.ndarray]:
        return {"g": r(e), "b": r(e)}

    blocks = [
        {"attn": {"c_attn": linear(e, 3 * e), "c_proj": linear(e, e)},
         "mlp": {"c_fc": linear(e, 4 * e), "c_proj": linear(4 * e, e)},
         "ln_1": norm(), "ln_2": norm()}
        for _ in range(cfg["n_layers"])
    ]
    return {"wte": r(cfg["vocab_size"], e), "wpe": r(cfg["context_length"], e),
            "g": r(e), "b": r(e), "blocks": blocks}


def test_matches_reference_loader():
    params = fake_gpt2_params(CFG)
    torch.manual_seed(0)
    ref = GPTModel(CFG).eval()
    mine = GPTModel(CFG).eval()
    ch05.load_weights_into_gpt(ref, params)
    load_weights_into_gpt(mine, params)

    ref_sd, mine_sd = ref.state_dict(), mine.state_dict()
    assert ref_sd.keys() == mine_sd.keys()
    for name in ref_sd:
        assert torch.allclose(ref_sd[name], mine_sd[name]), name

    idx = torch.randint(0, CFG["vocab_size"], (2, 8))
    assert torch.allclose(mine(idx), ref(idx), atol=1e-5)


def test_specific_placements():
    params = fake_gpt2_params(CFG, seed=1)
    model = GPTModel(CFG)
    load_weights_into_gpt(model, params)
    e = CFG["emb_dim"]
    c_attn = params["blocks"][1]["attn"]["c_attn"]
    att = model.trf_blocks[1].att
    assert torch.equal(att.W_key.weight.data, torch.tensor(c_attn["w"][:, e:2 * e].T))
    assert torch.equal(att.W_value.bias.data, torch.tensor(c_attn["b"][2 * e:]))
    fc = params["blocks"][0]["mlp"]["c_fc"]["w"]
    assert torch.equal(model.trf_blocks[0].ff.layers[0].weight.data, torch.tensor(fc.T))
    assert torch.equal(model.trf_blocks[0].norm2.shift.data, torch.tensor(params["blocks"][0]["ln_2"]["b"]))
    assert torch.equal(model.out_head.weight.data, torch.tensor(params["wte"]))
    assert torch.equal(model.final_norm.scale.data, torch.tensor(params["g"]))


def test_round_trip_from_model():
    """Export a model into the GPT-2 layout, load it into a fresh model, and get the same outputs."""
    torch.manual_seed(3)
    src = GPTModel(CFG).eval()
    src.out_head.weight = src.tok_emb.weight  # GPT-2 ties these

    def t(x: torch.Tensor) -> np.ndarray:
        return x.detach().numpy()

    blocks = []
    for blk in src.trf_blocks:
        att = blk.att
        blocks.append({
            "attn": {
                "c_attn": {"w": np.concatenate([t(att.W_query.weight.T), t(att.W_key.weight.T),
                                                t(att.W_value.weight.T)], axis=-1),
                           "b": np.concatenate([t(att.W_query.bias), t(att.W_key.bias), t(att.W_value.bias)])},
                "c_proj": {"w": t(att.out_proj.weight.T), "b": t(att.out_proj.bias)},
            },
            "mlp": {"c_fc": {"w": t(blk.ff.layers[0].weight.T), "b": t(blk.ff.layers[0].bias)},
                    "c_proj": {"w": t(blk.ff.layers[2].weight.T), "b": t(blk.ff.layers[2].bias)}},
            "ln_1": {"g": t(blk.norm1.scale), "b": t(blk.norm1.shift)},
            "ln_2": {"g": t(blk.norm2.scale), "b": t(blk.norm2.shift)},
        })
    params = {"wte": t(src.tok_emb.weight), "wpe": t(src.pos_emb.weight),
              "g": t(src.final_norm.scale), "b": t(src.final_norm.shift), "blocks": blocks}

    dst = GPTModel(CFG).eval()
    load_weights_into_gpt(dst, params)
    idx = torch.randint(0, CFG["vocab_size"], (2, 8))
    assert torch.allclose(dst(idx), src(idx), atol=1e-5)


def test_wrong_config_raises():
    params = fake_gpt2_params(CFG)
    with pytest.raises(ValueError):
        load_weights_into_gpt(GPTModel({**CFG, "emb_dim": 6}), params)
