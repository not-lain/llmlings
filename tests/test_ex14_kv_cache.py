import pytest
import torch

CFG = {"vocab_size": 50, "context_length": 16, "emb_dim": 16, "n_heads": 4,
       "n_layers": 2, "drop_rate": 0.0, "qkv_bias": True}


@pytest.fixture
def ex(load):
    return load("ex14_kv_cache")


def copy_weights(dst, src):
    # Reference modules may keep the causal mask in their state dict; ours must not.
    missing, unexpected = dst.load_state_dict(src.state_dict(), strict=False)
    assert not missing, f"missing keys: {missing}"
    assert all(k.endswith("mask") for k in unexpected), f"unexpected keys: {unexpected}"


def make_attention(ex):
    from llms_from_scratch.ch03 import MultiHeadAttention as RefMHA

    torch.manual_seed(0)
    ref = RefMHA(16, 16, context_length=12, dropout=0.0, num_heads=4, qkv_bias=True)
    att = ex.MultiHeadAttention(16, 16, context_length=12, dropout=0.0, num_heads=4, qkv_bias=True)
    copy_weights(att, ref)
    return att, ref


def make_models(ex):
    from llms_from_scratch.kv_cache.gpt2 import GPTModel as RefGPT

    torch.manual_seed(123)
    ref = RefGPT(CFG).eval()
    model = ex.GPTModel(CFG).eval()
    copy_weights(model, ref)
    return model, ref


def test_task1_no_cache_matches_reference(ex):
    att, ref = make_attention(ex)
    x = torch.randn(2, 7, 16)
    assert torch.allclose(att(x), ref(x), atol=1e-6)
    assert "mask" not in "".join(att.state_dict().keys())


def test_task1_cached_chunks_match_full_pass(ex):
    att, _ = make_attention(ex)
    x = torch.randn(2, 9, 16)
    full = att(x)

    att.reset_cache()
    pieces = [att(x[:, :4], use_cache=True)]
    assert att.ptr_current_pos == 4
    for t in range(4, 9):
        pieces.append(att(x[:, t:t + 1], use_cache=True))
    assert att.ptr_current_pos == 9
    assert att.cache_k.shape[0] == 2 and 9 in att.cache_k.shape
    assert torch.allclose(torch.cat(pieces, dim=1), full, atol=1e-5)


def test_task1_reset_cache(ex):
    att, _ = make_attention(ex)
    x = torch.randn(1, 5, 16)
    first = att(x, use_cache=True)
    att.reset_cache()
    assert att.cache_k is None and att.cache_v is None
    assert att.ptr_current_pos == 0
    assert torch.allclose(att(x, use_cache=True), first, atol=1e-6)


def test_task2_logits_match_reference(ex):
    model, ref = make_models(ex)
    idx = torch.randint(0, 50, (2, 10))
    with torch.no_grad():
        assert torch.allclose(model(idx), ref(idx), atol=1e-5)


def test_task2_cached_logits_match_reference_cache(ex):
    from llms_from_scratch.kv_cache.gpt2 import KVCache

    model, ref = make_models(ex)
    idx = torch.randint(0, 50, (2, 10))
    cache = KVCache(n_layers=CFG["n_layers"])
    ref.reset_kv_cache()
    model.reset_kv_cache()
    with torch.no_grad():
        for chunk in (idx[:, :6], idx[:, 6:7], idx[:, 7:10]):
            assert torch.allclose(model(chunk, use_cache=True), ref(chunk, cache=cache), atol=1e-5)
    assert model.current_pos == 10


def test_task2_reset_kv_cache(ex):
    model, _ = make_models(ex)
    idx = torch.randint(0, 50, (1, 6))
    with torch.no_grad():
        first = model(idx, use_cache=True)
        model.reset_kv_cache()
        assert model.current_pos == 0
        assert all(blk.att.cache_k is None and blk.att.ptr_current_pos == 0
                   for blk in model.trf_blocks)
        assert torch.allclose(model(idx, use_cache=True), first, atol=1e-6)


def test_task3_cached_generation_matches_uncached_reference(ex):
    from llms_from_scratch.ch04 import GPTModel as Ch04GPT, generate_text_simple

    torch.manual_seed(7)
    ref = Ch04GPT(CFG).eval()
    model = ex.GPTModel(CFG)
    copy_weights(model, ref)

    idx = torch.randint(0, 50, (2, 5))
    with torch.no_grad():
        expected = generate_text_simple(ref, idx, max_new_tokens=10, context_size=16)
    cached = ex.generate_text_simple_cached(model, idx, max_new_tokens=10)
    assert cached.shape == (2, 15)
    assert torch.equal(cached, expected)
    assert torch.equal(ex.generate_text_simple_cached(model, idx, 10, use_cache=False), expected)


def test_task3_repeat_generation_resets_cache(ex):
    model, _ = make_models(ex)
    idx = torch.randint(0, 50, (1, 4))
    first = ex.generate_text_simple_cached(model, idx, max_new_tokens=8)
    second = ex.generate_text_simple_cached(model, idx, max_new_tokens=8)
    assert torch.equal(first, second)
