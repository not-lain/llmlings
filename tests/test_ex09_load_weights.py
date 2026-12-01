import numpy as np
import pytest
import torch

from llms_from_scratch import ch05
from llms_from_scratch.ch04 import GPTModel

CFG = {"vocab_size": 40, "context_length": 8, "emb_dim": 12, "n_heads": 3,
       "n_layers": 2, "drop_rate": 0.0, "qkv_bias": True}


def fake_gpt2_params(cfg, seed=0):
    """Random arrays with the shapes of a real GPT-2 checkpoint."""
    rng = np.random.default_rng(seed)
    e = cfg["emb_dim"]

    def r(*shape):
        return rng.standard_normal(shape).astype(np.float32)

    def linear(n_in, n_out):
        return {"w": r(n_in, n_out), "b": r(n_out)}

    def norm():
        return {"g": r(e), "b": r(e)}

    blocks = [
        {"attn": {"c_attn": linear(e, 3 * e), "c_proj": linear(e, e)},
         "mlp": {"c_fc": linear(e, 4 * e), "c_proj": linear(4 * e, e)},
         "ln_1": norm(), "ln_2": norm()}
        for _ in range(cfg["n_layers"])
    ]
    return {"wte": r(cfg["vocab_size"], e), "wpe": r(cfg["context_length"], e),
            "g": r(e), "b": r(e), "blocks": blocks}


@pytest.fixture
def ex(load):
    return load("ex09_load_weights")


def test_task1_assign_returns_parameter(ex):
    left = torch.nn.Parameter(torch.zeros(2, 3))
    right = np.arange(6, dtype=np.float32).reshape(2, 3)
    out = ex.assign(left, right)
    assert isinstance(out, torch.nn.Parameter) and out.requires_grad
    assert torch.equal(out.data, torch.tensor(right))


def test_task1_assign_checks_shape(ex):
    left = torch.nn.Parameter(torch.zeros(2, 3))
    with pytest.raises(ValueError):
        ex.assign(left, np.zeros((3, 2), dtype=np.float32))


def test_task2_split_weight_and_bias(ex):
    w = np.arange(4 * 12, dtype=np.float32).reshape(4, 12)
    q, k, v = ex.split_qkv(w)
    assert q.shape == k.shape == v.shape == (4, 4)
    assert np.array_equal(np.concatenate([q, k, v], axis=-1), w)
    q_b, k_b, v_b = ex.split_qkv(np.arange(12))
    assert q_b.tolist() == [0, 1, 2, 3] and v_b.tolist() == [8, 9, 10, 11]


def test_task3_matches_reference_loader(ex):
    params = fake_gpt2_params(CFG)
    torch.manual_seed(0)
    ref = GPTModel(CFG).eval()
    mine = GPTModel(CFG).eval()
    ch05.load_weights_into_gpt(ref, params)
    ex.load_weights_into_gpt(mine, params)

    ref_sd, mine_sd = ref.state_dict(), mine.state_dict()
    assert ref_sd.keys() == mine_sd.keys()
    for name in ref_sd:
        assert torch.allclose(ref_sd[name], mine_sd[name]), name

    idx = torch.randint(0, CFG["vocab_size"], (2, 8))
    assert torch.allclose(mine(idx), ref(idx), atol=1e-5)


def test_task3_specific_placements(ex):
    params = fake_gpt2_params(CFG, seed=1)
    model = GPTModel(CFG)
    ex.load_weights_into_gpt(model, params)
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


def test_task3_round_trip_from_model(ex):
    """Export a model into the GPT-2 layout, load it into a fresh model, and get the same outputs."""
    torch.manual_seed(3)
    src = GPTModel(CFG).eval()
    src.out_head.weight = src.tok_emb.weight  # GPT-2 ties these

    def t(x):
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
    ex.load_weights_into_gpt(dst, params)
    idx = torch.randint(0, CFG["vocab_size"], (2, 8))
    assert torch.allclose(dst(idx), src(idx), atol=1e-5)


def test_task3_wrong_config_raises(ex):
    params = fake_gpt2_params(CFG)
    with pytest.raises(ValueError):
        ex.load_weights_into_gpt(GPTModel({**CFG, "emb_dim": 6}), params)
