import pytest
import torch


@pytest.fixture
def ex(load):
    return load("ex04_embeddings")


def test_task1_one_hot_matches_lookup(ex):
    torch.manual_seed(0)
    weight = torch.randn(10, 4)
    ids = torch.tensor([3, 0, 9, 3])
    out = ex.one_hot_embed(ids, weight)
    assert out.shape == (4, 4)
    assert torch.allclose(out, weight[ids])


def test_task2_shape(ex):
    emb = ex.InputEmbedding(vocab_size=50, emb_dim=8, context_length=6)
    out = emb(torch.randint(0, 50, (2, 5)))
    assert out.shape == (2, 5, 8)


def test_task2_matches_gpt_model_embedding(ex):
    from llms_from_scratch.ch04 import GPTModel

    cfg = {"vocab_size": 50, "context_length": 6, "emb_dim": 8, "n_heads": 2,
           "n_layers": 1, "drop_rate": 0.0, "qkv_bias": False}
    torch.manual_seed(0)
    ref = GPTModel(cfg)
    emb = ex.InputEmbedding(50, 8, 6)
    emb.tok_emb.load_state_dict(ref.tok_emb.state_dict())
    emb.pos_emb.load_state_dict(ref.pos_emb.state_dict())

    idx = torch.randint(0, 50, (3, 6))
    expected = ref.tok_emb(idx) + ref.pos_emb(torch.arange(6))
    assert torch.allclose(emb(idx), expected)


def test_task2_same_token_differs_by_position(ex):
    torch.manual_seed(0)
    emb = ex.InputEmbedding(50, 8, 6)
    out = emb(torch.tensor([[7, 7]]))
    assert not torch.allclose(out[0, 0], out[0, 1])
