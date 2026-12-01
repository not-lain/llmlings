# Byte pair encoding

A word-level vocabulary has a problem: any word it hasn't seen becomes `<|unk|>`.
Byte pair encoding (BPE), the tokenizer behind GPT-2, avoids this.
It starts from the 256 possible byte values, so it can encode any text.
Then it learns merges: it finds the most frequent pair of adjacent tokens and replaces it with a new token, again and again.
Common words end up as one token, and rare words are split into smaller pieces.
These exercises are a small byte-level version of the book's bonus BPE notebook.

```
"aaabdaaabac"            a   a b d a   a b a c
merge (a, a)   -> 256:   256 a b d 256 a b a c
merge (256, a) -> 257:   257   b d 257   b a c
```

## Exercises

- `bpe1.py`: count how often each adjacent pair of ids occurs.
- `bpe2.py`: replace every occurrence of one pair with a new id.
- `bpe3.py`: train BPE by repeatedly merging the most frequent pair.
- `bpe4.py`: `BPETokenizer`, a full tokenizer with a byte vocabulary, `encode` and `decode`.

## Further information

- [BPE from scratch, simple version](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch02/05_bpe-from-scratch/bpe-from-scratch-simple.ipynb)
- [BPE from scratch, full version](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch02/05_bpe-from-scratch/bpe-from-scratch.ipynb)
- [Comparing BPE implementations with tiktoken](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch02/02_bonus_bytepair-encoder/compare-bpe-tiktoken.ipynb)
- [Chapter 2 notebook, section 2.5](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch02/01_main-chapter-code/ch02.ipynb)
