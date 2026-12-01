import pytest
import torch

from llms_from_scratch import ch03

# The "Your journey starts with one step" embeddings from section 3.3
INPUTS = torch.tensor(
    [[0.43, 0.15, 0.89],
     [0.55, 0.87, 0.66],
     [0.57, 0.85, 0.64],
     [0.22, 0.58, 0.33],
     [0.77, 0.25, 0.10],
     [0.05, 0.80, 0.55]]
)


@pytest.fixture
def ex(load):
    return load("ex05_attention")


def test_task1_matches_book_values(ex):
    scores, weights, context = ex.simple_attention(INPUTS)
    assert scores.shape == (6, 6) and weights.shape == (6, 6) and context.shape == (6, 3)
    expected_scores = torch.tensor([0.9544, 1.4950, 1.4754, 0.8434, 0.7070, 1.0865])
    assert torch.allclose(scores[1], expected_scores, atol=1e-4)
    assert torch.allclose(context[1], torch.tensor([0.4419, 0.6515, 0.5683]), atol=1e-4)


def test_task1_properties(ex):
    torch.manual_seed(0)
    x = torch.randn(5, 4)
    scores, weights, context = ex.simple_attention(x)
    assert torch.allclose(scores, scores.T)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(5))
    expected = torch.stack([(weights[i][:, None] * x).sum(0) for i in range(5)])
    assert torch.allclose(context, expected, atol=1e-6)


def test_task2_matches_reference(ex):
    torch.manual_seed(123)
    ref = ch03.SelfAttention_v2(3, 2)
    sa = ex.SelfAttention_v2(3, 2)
    sa.load_state_dict(ref.state_dict())
    assert torch.allclose(sa(INPUTS), ref(INPUTS), atol=1e-6)


def test_task2_qkv_bias(ex):
    assert ex.SelfAttention_v2(3, 2, qkv_bias=True).W_query.bias is not None
    assert ex.SelfAttention_v2(3, 2).W_query.bias is None


def test_task3_mask_buffer(ex):
    ca = ex.CausalAttention(3, 2, context_length=6, dropout=0.0)
    assert "mask" in dict(ca.named_buffers())
    assert torch.equal(ca.mask, torch.triu(torch.ones(6, 6), diagonal=1))


def test_task3_matches_reference(ex):
    torch.manual_seed(123)
    ref = ch03.CausalAttention(3, 2, 6, 0.0)
    ca = ex.CausalAttention(3, 2, 6, 0.0)
    ca.load_state_dict(ref.state_dict())
    batch = torch.stack((INPUTS, INPUTS.flip(0)))
    assert torch.allclose(ca(batch), ref(batch), atol=1e-6)
    # Fewer tokens than context_length
    assert torch.allclose(ca(batch[:, :4]), ref(batch[:, :4]), atol=1e-6)


def test_task3_is_causal(ex):
    torch.manual_seed(0)
    ca = ex.CausalAttention(4, 4, 8, 0.0)
    x = torch.randn(1, 8, 4)
    x2 = x.clone()
    x2[0, 5:] = torch.randn(3, 4)
    out, out2 = ca(x), ca(x2)
    assert torch.allclose(out[0, :5], out2[0, :5], atol=1e-6)
    assert not torch.allclose(out[0, 5:], out2[0, 5:])


def test_task3_dropout_only_in_train_mode(ex):
    torch.manual_seed(0)
    ca = ex.CausalAttention(4, 4, 8, dropout=0.5)
    x = torch.randn(2, 8, 4)
    ca.eval()
    assert torch.allclose(ca(x), ca(x))
    ca.train()
    assert not torch.allclose(ca(x), ca(x))


def test_task4_attributes(ex):
    mha = ex.MultiHeadAttention(6, 8, context_length=5, dropout=0.0, num_heads=4)
    assert mha.head_dim == 2 and mha.num_heads == 4 and mha.d_out == 8
    assert mha.out_proj.weight.shape == (8, 8)
    assert torch.equal(mha.mask, torch.triu(torch.ones(5, 5), diagonal=1))
    with pytest.raises(AssertionError):
        ex.MultiHeadAttention(6, 9, 5, 0.0, num_heads=4)


@pytest.mark.parametrize("num_heads,qkv_bias", [(1, False), (2, True), (4, False)])
def test_task4_matches_reference(ex, num_heads, qkv_bias):
    torch.manual_seed(123)
    ref = ch03.MultiHeadAttention(6, 8, 7, 0.0, num_heads, qkv_bias)
    mha = ex.MultiHeadAttention(6, 8, 7, 0.0, num_heads, qkv_bias)
    mha.load_state_dict(ref.state_dict())
    x = torch.randn(3, 7, 6)
    assert torch.allclose(mha(x), ref(x), atol=1e-6)
    assert torch.allclose(mha(x[:, :3]), ref(x[:, :3]), atol=1e-6)


def test_task4_is_causal(ex):
    torch.manual_seed(0)
    mha = ex.MultiHeadAttention(4, 8, 6, 0.0, num_heads=2)
    x = torch.randn(2, 6, 4)
    x2 = x.clone()
    x2[:, -1] += 1.0
    out, out2 = mha(x), mha(x2)
    assert torch.allclose(out[:, :-1], out2[:, :-1], atol=1e-6)
    assert not torch.allclose(out[:, -1], out2[:, -1])
