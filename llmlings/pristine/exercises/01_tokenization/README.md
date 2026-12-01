# Tokenization

A language model can't read text directly. It only works with numbers.
Tokenization is the first step: split the text into small pieces (tokens) and give each piece an integer id.
In this topic you build a simple word-level tokenizer, the same way chapter 2 of the book does.
You split text on whitespace and punctuation, build a vocabulary, and map tokens to ids and back.
Then you add special tokens: `<|unk|>` for words the vocabulary has never seen, and `<|endoftext|>` to mark where one document ends.

```
"the last he painted, you know"
  -> ["the", "last", "he", "painted", ",", "you", "know"]
  -> [988, 602, 533, 746, 5, 1126, 596]     (ids from the vocab of "The Verdict")
```

## Exercises

- `tokenizer1.py`: split text into word and punctuation tokens with a regex.
- `tokenizer2.py`: build a sorted vocabulary that maps each token to an id, with special tokens at the end.
- `tokenizer3.py`: `SimpleTokenizerV1`, which encodes text to ids and decodes ids back to text.
- `tokenizer4.py`: `SimpleTokenizerV2`, which maps unknown words to `<|unk|>` instead of failing.

## Further information

- [Chapter 2 notebook, sections 2.2 to 2.4](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch02/01_main-chapter-code/ch02.ipynb)
- [Chapter 2 exercise solutions](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch02/01_main-chapter-code/exercise-solutions.ipynb)
- [Bonus: SimpleTokenizerV3](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch02/06_bonus_simple-tokenizer-v3/simple-tokenizer-v3.ipynb)
