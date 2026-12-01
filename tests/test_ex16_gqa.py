import pytest
import torch
import torch.nn.functional as F

from llms_from_scratch.llama3 import apply_rope, compute_rope_params


@pytest.fixture
def ex(load):
    return load("ex16_gqa")


def causal_mask(n):
    return torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)


def test_task1_kv_cache_bytes(ex):
    # GPT-2 small, fp32: 2 * 12 heads * 1024 tokens * 64 dims * 4 bytes * 12 layers
    assert ex.kv_cache_bytes(1, 1024, 768, 12, 12, 12, 4) == 75_497_472
    # Llama 3.2 1B at full context in bf16: MHA vs GQA with 8 kv heads
    mha = ex.kv_cache_bytes(1, 131_072, 2048, 32, 32, 16, 2)
    gqa = ex.kv_cache_bytes(1, 131_072, 2048, 32, 8, 16, 2)
    assert mha == 17_179_869_184
    assert gqa == 4_294_967_296
    assert ex.kv_cache_bytes(4, 131_072, 2048, 32, 8, 16, 2) == 4 * gqa


def test_task2_expand_kv_order(ex):
    x = torch.arange(2.0).view(1, 2, 1, 1).expand(1, 2, 3, 4)
    out = ex.expand_kv(x, 3)
    assert out.shape == (1, 6, 3, 4)
    assert out[0, :, 0, 0].tolist() == [0, 0, 0, 1, 1, 1]


def test_task3_matches_llama3_gqa(ex):
    from llms_from_scratch.llama3 import GroupedQueryAttention as RefGQA

    torch.manual_seed(0)
    ref = RefGQA(d_in=16, d_out=32, num_heads=8, num_kv_groups=2)
    att = ex.GroupedQueryAttention(d_in=16, d_out=32, num_heads=8, num_kv_groups=2)
    att.load_state_dict(ref.state_dict())
    assert att.W_key.weight.shape == (8, 16)

    cos, sin = compute_rope_params(head_dim=4, context_length=12)
    x = torch.randn(2, 10, 16)
    mask = causal_mask(12)
    assert torch.allclose(att(x, mask, cos, sin), ref(x, mask, cos, sin), atol=1e-6)


def test_task3_one_group_per_head_is_mha_with_rope(ex):
    torch.manual_seed(0)
    att = ex.GroupedQueryAttention(d_in=16, d_out=16, num_heads=4, num_kv_groups=4)
    cos, sin = compute_rope_params(head_dim=4, context_length=8)
    x = torch.randn(2, 8, 16)

    def heads(t):
        return t.view(2, 8, 4, 4).transpose(1, 2)

    q = apply_rope(heads(att.W_query(x)), cos, sin)
    k = apply_rope(heads(att.W_key(x)), cos, sin)
    v = heads(att.W_value(x))
    ctx = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    expected = att.out_proj(ctx.transpose(1, 2).reshape(2, 8, 16))

    assert torch.allclose(att(x, causal_mask(8), cos, sin), expected, atol=1e-5)


def test_task3_gqa_equals_mha_with_duplicated_kv_weights(ex):
    torch.manual_seed(0)
    gqa = ex.GroupedQueryAttention(d_in=16, d_out=16, num_heads=4, num_kv_groups=2)
    mha = ex.GroupedQueryAttention(d_in=16, d_out=16, num_heads=4, num_kv_groups=4)
    with torch.no_grad():
        mha.W_query.weight.copy_(gqa.W_query.weight)
        mha.out_proj.weight.copy_(gqa.out_proj.weight)
        for name in ("W_key", "W_value"):
            w = getattr(gqa, name).weight.view(2, 4, 16)  # (groups, head_dim, d_in)
            getattr(mha, name).weight.copy_(w.repeat_interleave(2, dim=0).reshape(16, 16))

    cos, sin = compute_rope_params(head_dim=4, context_length=6)
    x = torch.randn(1, 6, 16)
    mask = causal_mask(6)
    assert torch.allclose(gqa(x, mask, cos, sin), mha(x, mask, cos, sin), atol=1e-5)


def test_task3_is_causal(ex):
    torch.manual_seed(0)
    att = ex.GroupedQueryAttention(d_in=8, d_out=8, num_heads=2, num_kv_groups=1)
    cos, sin = compute_rope_params(head_dim=4, context_length=6)
    x = torch.randn(1, 6, 8)
    x2 = x.clone()
    x2[:, 4:] = torch.randn(1, 2, 8)
    mask = causal_mask(6)
    assert torch.allclose(att(x, mask, cos, sin)[:, :4], att(x2, mask, cos, sin)[:, :4], atol=1e-6)
