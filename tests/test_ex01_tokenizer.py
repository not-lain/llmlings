import pytest


@pytest.fixture
def ex(load):
    return load("ex01_tokenizer")


SPECIALS = ["<|endoftext|>", "<|unk|>"]


def test_task1_split_example(ex):
    assert ex.split_text("Hello, world. Is this-- a test?") == [
        "Hello", ",", "world", ".", "Is", "this", "--", "a", "test", "?"]


def test_task1_split_verdict(ex, verdict_text):
    tokens = ex.split_text(verdict_text)
    assert len(tokens) == 4690
    assert tokens[:6] == ["I", "HAD", "always", "thought", "Jack", "Gisburn"]
    assert all(t and t == t.strip() for t in tokens)


def test_task2_vocab_size(ex, verdict_text):
    vocab = ex.build_vocab(verdict_text)
    assert len(vocab) == 1130
    assert sorted(vocab.values()) == list(range(1130))


def test_task2_vocab_sorted_and_specials_last(ex, verdict_text):
    vocab = ex.build_vocab(verdict_text, SPECIALS)
    assert len(vocab) == 1132
    assert vocab["<|endoftext|>"] == 1130
    assert vocab["<|unk|>"] == 1131
    regular = sorted((i, s) for s, i in vocab.items() if i < 1130)
    assert [s for _, s in regular] == sorted(s for _, s in regular)
    assert vocab["!"] == 0


def test_task3_encode_matches_book(ex, verdict_text):
    tok = ex.SimpleTokenizerV1(ex.build_vocab(verdict_text))
    text = """"It's the last he painted, you know,"
           Mrs. Gisburn said with pardonable pride."""
    assert tok.encode(text) == [1, 56, 2, 850, 988, 602, 533, 746, 5, 1126, 596,
                                5, 1, 67, 7, 38, 851, 1108, 754, 793, 7]


def test_task3_decode_fixes_punctuation(ex, verdict_text):
    tok = ex.SimpleTokenizerV1(ex.build_vocab(verdict_text))
    text = "Mrs. Gisburn said, with pardonable pride, that it was the last!"
    assert tok.decode(tok.encode(text)) == text
    # The book's decode is lossy around apostrophes: "It's" comes back as "It' s".
    assert tok.decode(tok.encode("It's the last")) == "It' s the last"
    assert set(tok.int_to_str) == set(range(1130))


def test_task3_unknown_word_raises(ex, verdict_text):
    tok = ex.SimpleTokenizerV1(ex.build_vocab(verdict_text))
    with pytest.raises(KeyError):
        tok.encode("Hello, do you like tea?")


def test_task4_unknown_and_endoftext(ex, verdict_text):
    tok = ex.SimpleTokenizerV2(ex.build_vocab(verdict_text, SPECIALS))
    text = "Hello, do you like tea? <|endoftext|> In the sunlit terraces of the palace."
    ids = tok.encode(text)
    assert ids == [1131, 5, 355, 1126, 628, 975, 10, 1130, 55, 988, 956, 984,
                   722, 988, 1131, 7]
    assert tok.decode(ids) == (
        "<|unk|>, do you like tea? <|endoftext|> In the sunlit terraces of the <|unk|>.")


def test_task4_known_text_round_trips(ex, verdict_text):
    tok = ex.SimpleTokenizerV2(ex.build_vocab(verdict_text, SPECIALS))
    text = "I had always thought Jack Gisburn rather a cheap genius."
    ids = tok.encode(text)
    assert 1131 not in ids
    assert tok.decode(ids) == text
