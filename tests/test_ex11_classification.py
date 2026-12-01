import pandas as pd
import pytest
import tiktoken
import torch
from torch.utils.data import DataLoader, TensorDataset

from llms_from_scratch import ch06
from llms_from_scratch.ch04 import GPTModel

CFG = {"vocab_size": 50257, "context_length": 16, "emb_dim": 8, "n_heads": 2,
       "n_layers": 2, "drop_rate": 0.0, "qkv_bias": False}

TEXTS = [
    "You won a free prize, call now!",
    "Are we still meeting for lunch?",
    "URGENT: claim your reward today by texting WIN to 12345",
    "ok",
    "See you tomorrow at the station, don't be late please",
    "Free entry in a weekly competition",
]


@pytest.fixture
def ex(load):
    return load("ex11_classification")


@pytest.fixture
def tokenizer():
    return tiktoken.get_encoding("gpt2")


def make_label_df(n_ham=12, n_spam=4):
    rows = [{"Label": "ham", "Text": f"ham message {i}"} for i in range(n_ham)]
    rows += [{"Label": "spam", "Text": f"spam message {i}"} for i in range(n_spam)]
    return pd.DataFrame(rows)


def make_classifier(seed=0):
    torch.manual_seed(seed)
    model = GPTModel(CFG)
    model.out_head = torch.nn.Linear(CFG["emb_dim"], 2)
    model.eval()
    return model


def test_task1_balanced_matches_reference(ex):
    df = make_label_df()
    out = ex.create_balanced_dataset(df)
    expected = ch06.create_balanced_dataset(df)
    assert (out["Label"] == "spam").sum() == (out["Label"] == "ham").sum() == 4
    pd.testing.assert_frame_equal(out, expected)


def test_task1_random_split_matches_reference(ex):
    df = make_label_df(20, 10)
    parts = ex.random_split(df, 0.7, 0.1)
    expected = ch06.random_split(df, 0.7, 0.1)
    assert [len(p) for p in parts] == [21, 3, 6]
    for got, exp in zip(parts, expected):
        pd.testing.assert_frame_equal(got, exp)


@pytest.mark.parametrize("max_length", [None, 5, 30])
def test_task2_dataset_matches_reference(ex, tokenizer, tmp_path, max_length):
    df = pd.DataFrame({"Text": TEXTS, "Label": [1, 0, 1, 0, 0, 1]})
    csv = tmp_path / "data.csv"
    df.to_csv(csv, index=None)
    ref = ch06.SpamDataset(csv, tokenizer, max_length=max_length)
    ds = ex.SpamDataset(df, tokenizer, max_length=max_length)

    assert len(ds) == len(ref)
    assert ds.max_length == ref.max_length
    assert ds.encoded_texts == ref.encoded_texts
    for i in range(len(ds)):
        x, y = ds[i]
        rx, ry = ref[i]
        assert x.dtype == torch.long and y.dtype == torch.long
        assert torch.equal(x, rx) and torch.equal(y, ry)


def test_task2_pads_with_endoftext(ex, tokenizer):
    df = pd.DataFrame({"Text": ["ok", "a much longer message here"], "Label": [0, 1]})
    ds = ex.SpamDataset(df, tokenizer)
    x, _ = ds[0]
    assert x.shape == (ds.max_length,)
    assert x[1:].eq(50256).all()


def test_task3_trainable_params(ex):
    torch.manual_seed(0)
    model = ex.convert_to_classifier(GPTModel(CFG), num_classes=3)
    assert isinstance(model.out_head, torch.nn.Linear)
    assert model.out_head.weight.shape == (3, CFG["emb_dim"])
    assert model.out_head.bias is not None

    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    last = CFG["n_layers"] - 1
    expected = {n for n, _ in model.named_parameters()
                if n.startswith(f"trf_blocks.{last}.")
                or n.startswith("final_norm.")
                or n.startswith("out_head.")}
    assert trainable == expected
    assert not any(n.startswith("trf_blocks.0.") for n in trainable)
    assert "tok_emb.weight" not in trainable

    out = model(torch.randint(0, 100, (2, 5)))
    assert out.shape == (2, 5, 3)


def test_task4_loss_matches_reference(ex):
    model = make_classifier()
    torch.manual_seed(1)
    x = torch.randint(0, CFG["vocab_size"], (4, 10))
    y = torch.tensor([0, 1, 1, 0])
    loss = ex.calc_loss_batch(x, y, model, "cpu")
    expected = ch06.calc_loss_batch(x, y, model, "cpu")
    assert loss.requires_grad
    assert torch.allclose(loss, expected)


@pytest.mark.parametrize("num_batches", [None, 2, 100])
def test_task4_accuracy_matches_reference(ex, num_batches):
    model = make_classifier()
    torch.manual_seed(2)
    x = torch.randint(0, CFG["vocab_size"], (20, 8))
    y = torch.randint(0, 2, (20,))
    loader = DataLoader(TensorDataset(x, y), batch_size=3)
    acc = ex.calc_accuracy_loader(loader, model, "cpu", num_batches=num_batches)
    expected = ch06.calc_accuracy_loader(loader, model, "cpu", num_batches=num_batches)
    assert acc == pytest.approx(expected)


def test_task4_accuracy_perfect_and_zero(ex):
    model = make_classifier()
    with torch.no_grad():
        model.out_head.weight.zero_()
        model.out_head.bias.copy_(torch.tensor([0.0, 5.0]))
    x = torch.randint(0, CFG["vocab_size"], (6, 4))
    ones = DataLoader(TensorDataset(x, torch.ones(6, dtype=torch.long)), batch_size=4)
    zeros = DataLoader(TensorDataset(x, torch.zeros(6, dtype=torch.long)), batch_size=4)
    assert ex.calc_accuracy_loader(ones, model, "cpu") == 1.0
    assert ex.calc_accuracy_loader(zeros, model, "cpu") == 0.0


def test_task5_classify_matches_reference(ex, tokenizer):
    model = make_classifier()
    for text in TEXTS:
        for max_length in (4, 12, 16):
            got = ex.classify_text(text, model, tokenizer, "cpu", max_length=max_length)
            exp = ch06.classify_review(text, model, tokenizer, "cpu", max_length=max_length)
            assert got == exp


@pytest.mark.parametrize("bias,label", [([5.0, 0.0], "not spam"), ([0.0, 5.0], "spam")])
def test_task5_label_names(ex, tokenizer, bias, label):
    model = make_classifier()
    with torch.no_grad():
        model.out_head.weight.zero_()
        model.out_head.bias.copy_(torch.tensor(bias))
    assert ex.classify_text("hello", model, tokenizer, "cpu", max_length=8) == label
