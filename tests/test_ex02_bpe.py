import pytest


@pytest.fixture
def ex(load):
    return load("ex02_bpe")


TOY = "aaabdaaabac"  # a=97, b=98, c=99, d=100


def test_task1_pair_counts(ex):
    counts = ex.get_pair_counts([1, 2, 3, 1, 2])
    assert counts == {(1, 2): 2, (2, 3): 1, (3, 1): 1}
    assert list(counts) == [(1, 2), (2, 3), (3, 1)]
    assert ex.get_pair_counts([7]) == {}


def test_task2_merge_pair(ex):
    assert ex.merge_pair([1, 2, 3, 1, 2], (1, 2), 9) == [9, 3, 9]
    assert ex.merge_pair([5, 5, 5], (5, 5), 9) == [9, 5]
    assert ex.merge_pair([1, 2], (2, 1), 9) == [1, 2]
    assert ex.merge_pair([], (1, 2), 9) == []


def test_task3_known_merges_on_toy_corpus(ex):
    merges = ex.train_bpe(TOY, 3)
    assert list(merges.items()) == [((97, 97), 256), ((256, 97), 257), ((257, 98), 258)]


def test_task3_stops_when_nothing_left(ex):
    # "aaaa" -> [256, 256] -> [257]; no more pairs after two merges.
    assert ex.train_bpe("aaaa", 10) == {(97, 97): 256, (256, 256): 257}


def test_task4_vocab_grows_by_num_merges(ex, verdict_text):
    tok = ex.BPETokenizer(verdict_text, 50)
    assert len(tok.merges) == 50
    assert len(tok.vocab) == 256 + 50
    assert all(tok.vocab[i] == bytes([i]) for i in range(256))
    for (a, b), new_id in tok.merges.items():
        assert tok.vocab[new_id] == tok.vocab[a] + tok.vocab[b]


def test_task4_toy_encode(ex):
    tok = ex.BPETokenizer(TOY, 3)
    assert tok.vocab[258] == b"aaab"
    assert tok.encode(TOY) == [258, 100, 258, 97, 99]
    assert tok.decode([258, 100]) == "aaabd"


@pytest.mark.parametrize("text", [
    "Jack embraced beauty through art and life.",
    "zebra quixotic 12345 !?",
    "unicode: café, 日本語, emoji \U0001F600",
    "",
])
def test_task4_round_trip(ex, verdict_text, text):
    tok = ex.BPETokenizer(verdict_text[:5000], 100)
    ids = tok.encode(text)
    assert tok.decode(ids) == text


def test_task4_compression(ex, verdict_text):
    tok = ex.BPETokenizer(verdict_text, 200)
    sample = verdict_text[:2000]
    ids = tok.encode(sample)
    assert len(ids) < 0.7 * len(sample.encode("utf-8"))
    assert any(i >= 256 for i in ids)
