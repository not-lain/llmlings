import pytest
import torch


@pytest.fixture
def ex(load):
    return load("ex15_llama_parts")


def test_task1_matches_torch_rmsnorm(ex):
    torch.manual_seed(0)
    ref = torch.nn.RMSNorm(8, eps=1e-5)
    with torch.no_grad():
        ref.weight.copy_(torch.randn(8))
    norm = ex.RMSNorm(8)
    assert torch.allclose(norm.weight, torch.ones(8))
    norm.load_state_dict(ref.state_dict())

    x = torch.randn(2, 3, 8) * 5
    assert torch.allclose(norm(x), ref(x), atol=1e-6)


def test_task1_unit_rms_and_bfloat16(ex):
    norm = ex.RMSNorm(16)
    x = torch.randn(4, 16) * 10 + 3
    out = norm(x)
    assert torch.allclose(out.pow(2).mean(dim=-1), torch.ones(4), atol=1e-4)
    out_bf16 = norm.to(torch.bfloat16)(x.to(torch.bfloat16))
    assert out_bf16.dtype == torch.bfloat16


def test_task2_silu(ex):
    x = torch.linspace(-6, 6, 101)
    assert torch.allclose(ex.SiLU()(x), torch.nn.functional.silu(x), atol=1e-6)


def test_task3_matches_llama3_feedforward(ex):
    from llms_from_scratch.llama3 import FeedForward as RefFF

    cfg = {"emb_dim": 8, "hidden_dim": 20, "dtype": torch.float32}
    torch.manual_seed(0)
    ref = RefFF(cfg)
    ff = ex.FeedForward(cfg)
    ff.load_state_dict(ref.state_dict())

    x = torch.randn(2, 5, 8)
    assert torch.allclose(ff(x), ref(x), atol=1e-6)


def test_task4_matches_llama3_rope(ex):
    from llms_from_scratch.llama3 import apply_rope, compute_rope_params

    cos, sin = ex.compute_rope_params(head_dim=16, theta_base=500_000, context_length=32)
    ref_cos, ref_sin = compute_rope_params(head_dim=16, theta_base=500_000, context_length=32)
    assert cos.shape == (32, 16)
    assert torch.allclose(cos, ref_cos, atol=1e-6)
    assert torch.allclose(sin, ref_sin, atol=1e-6)

    torch.manual_seed(0)
    x = torch.randn(2, 3, 10, 16)
    assert torch.allclose(ex.apply_rope(x, cos, sin), apply_rope(x, ref_cos, ref_sin), atol=1e-6)


def test_task4_position_zero_is_identity(ex):
    cos, sin = ex.compute_rope_params(head_dim=8, context_length=4)
    x = torch.randn(1, 1, 1, 8)
    assert torch.allclose(ex.apply_rope(x, cos, sin), x)


def test_task4_preserves_norms(ex):
    cos, sin = ex.compute_rope_params(head_dim=32, context_length=64)
    x = torch.randn(2, 4, 64, 32)
    out = ex.apply_rope(x, cos, sin)
    assert torch.allclose(out.norm(dim=-1), x.norm(dim=-1), atol=1e-4)


def test_task4_dot_product_depends_on_relative_position(ex):
    torch.manual_seed(0)
    seq_len, head_dim = 20, 16
    cos, sin = ex.compute_rope_params(head_dim=head_dim, context_length=seq_len)
    # The same query and key vector at every position.
    q = ex.apply_rope(torch.randn(head_dim).expand(1, 1, seq_len, head_dim), cos, sin)[0, 0]
    k = ex.apply_rope(torch.randn(head_dim).expand(1, 1, seq_len, head_dim), cos, sin)[0, 0]
    scores = q @ k.T  # scores[m, n] = q_m . k_n

    for offset in (0, 1, 5):
        diag = torch.diagonal(scores, offset=-offset)  # m - n == offset
        assert torch.allclose(diag, diag[0].expand_as(diag), atol=1e-4)
    # And it does depend on the offset.
    assert not torch.isclose(scores[3, 3], scores[4, 3], atol=1e-3)


def test_task5_llama31_frequency_scaling(ex):
    from llms_from_scratch.llama3 import LLAMA32_CONFIG_1B, compute_rope_params

    freq_config = LLAMA32_CONFIG_1B["rope_freq"]
    cos, sin = ex.compute_rope_params(64, 500_000, 1024, freq_config=freq_config)
    ref_cos, ref_sin = compute_rope_params(64, 500_000, 1024, freq_config=freq_config)
    assert torch.allclose(cos, ref_cos, atol=1e-5)
    assert torch.allclose(sin, ref_sin, atol=1e-5)

    plain_cos, _ = ex.compute_rope_params(64, 500_000, 1024)
    assert not torch.allclose(cos, plain_cos)
