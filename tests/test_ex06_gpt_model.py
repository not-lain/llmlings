import pytest
import torch

from llms_from_scratch import ch04

TINY = {"vocab_size": 60, "context_length": 8, "emb_dim": 16, "n_heads": 4,
        "n_layers": 2, "drop_rate": 0.0, "qkv_bias": False}

GPT_CONFIG_124M = {"vocab_size": 50257, "context_length": 1024, "emb_dim": 768,
                   "n_heads": 12, "n_layers": 12, "drop_rate": 0.1, "qkv_bias": False}


@pytest.fixture
def ex(load):
    return load("ex06_gpt_model")


def test_task1_layernorm_matches_reference(ex):
    torch.manual_seed(0)
    ref = ch04.LayerNorm(5)
    ref.scale.data = torch.randn(5)
    ref.shift.data = torch.randn(5)
    ln = ex.LayerNorm(5)
    assert ln.eps == 1e-5
    ln.load_state_dict(ref.state_dict())
    x = torch.randn(3, 4, 5) * 3 + 2
    assert torch.allclose(ln(x), ref(x), atol=1e-6)


def test_task1_layernorm_normalizes(ex):
    torch.manual_seed(0)
    out = ex.LayerNorm(6)(torch.randn(4, 6) * 5 + 3)
    assert torch.allclose(out.mean(dim=-1), torch.zeros(4), atol=1e-5)
    assert torch.allclose(out.var(dim=-1, unbiased=False), torch.ones(4), atol=1e-3)


def test_task1_gelu(ex):
    x = torch.linspace(-5, 5, 101)
    out = ex.GELU()(x)
    assert torch.allclose(out, ch04.GELU()(x), atol=1e-6)
    assert torch.allclose(out, torch.nn.functional.gelu(x, approximate="tanh"), atol=1e-6)


def test_task2_feedforward_matches_reference(ex):
    torch.manual_seed(0)
    ref = ch04.FeedForward(TINY)
    ff = ex.FeedForward(TINY)
    ff.load_state_dict(ref.state_dict())
    x = torch.randn(2, 5, 16)
    assert torch.allclose(ff(x), ref(x), atol=1e-6)


def test_task2_block_matches_reference(ex):
    torch.manual_seed(0)
    ref = ch04.TransformerBlock(TINY)
    for p in ref.parameters():
        p.data = torch.randn_like(p) * 0.3
    block = ex.TransformerBlock(TINY)
    block.load_state_dict(ref.state_dict())
    x = torch.randn(2, 6, 16)
    assert torch.allclose(block(x), ref(x), atol=1e-5)


def test_task2_block_has_shortcuts(ex):
    block = ex.TransformerBlock(TINY)
    for p in block.parameters():
        torch.nn.init.zeros_(p)
    x = torch.randn(2, 6, 16)
    # With all-zero weights both sub-layers output zero, so only the shortcut remains
    assert torch.allclose(block(x), x)


def test_task3_gpt_matches_reference(ex):
    torch.manual_seed(0)
    ref = ch04.GPTModel(TINY)
    model = ex.GPTModel(TINY)
    model.load_state_dict(ref.state_dict())
    idx = torch.randint(0, 60, (3, 8))
    out = model(idx)
    assert out.shape == (3, 8, 60)
    assert torch.allclose(out, ref(idx), atol=1e-5)
    assert torch.allclose(model(idx[:, :3]), ref(idx[:, :3]), atol=1e-5)


@pytest.mark.parametrize("qkv_bias", [False, True])
@pytest.mark.parametrize("weight_tying", [False, True])
def test_task4_count_matches_reference_model(ex, qkv_bias, weight_tying):
    cfg = {**TINY, "qkv_bias": qkv_bias, "n_layers": 3}
    model = ch04.GPTModel(cfg)
    expected = sum(p.numel() for p in model.parameters())
    if weight_tying:
        expected -= model.out_head.weight.numel()
    assert ex.count_parameters(cfg, weight_tying=weight_tying) == expected


def test_task4_gpt2_124m(ex):
    assert ex.count_parameters(GPT_CONFIG_124M) == 163_009_536
    assert ex.count_parameters(GPT_CONFIG_124M, weight_tying=True) == 124_412_160


def test_task5_generate_matches_reference(ex):
    torch.manual_seed(0)
    model = ch04.GPTModel(TINY).eval()
    idx = torch.randint(0, 60, (2, 3))
    out = ex.generate_text_simple(model, idx, max_new_tokens=10, context_size=8)
    assert out.shape == (2, 13)
    assert torch.equal(out[:, :3], idx)
    assert torch.equal(out, ch04.generate_text_simple(model, idx, 10, 8))


def test_task5_crops_context(ex):
    seen = []

    class Recorder(torch.nn.Module):
        def forward(self, idx):
            seen.append(idx.shape[1])
            logits = torch.zeros(idx.shape[0], idx.shape[1], 10)
            logits[:, :, 7] = 1.0
            return logits

    out = ex.generate_text_simple(Recorder(), torch.tensor([[1, 2, 3, 4]]), 3, context_size=2)
    assert out.tolist() == [[1, 2, 3, 4, 7, 7, 7]]
    assert seen == [2, 2, 2]
