# Embeddings

Token ids are just labels, so the model first turns each id into a vector of numbers it can learn.
An embedding layer is a lookup table with one row per token.
Looking up a row gives the same result as multiplying a one-hot vector by the weight matrix, only much faster.
Attention on its own doesn't know the order of the tokens.
So GPT also learns a second table with one vector per position, and adds it to the token vector.

```
token ids (batch, seq_len)
  -> tok_emb(ids)            (batch, seq_len, emb_dim)
  +  pos_emb(0..seq_len-1)   (seq_len, emb_dim), broadcast over the batch
  =  input embeddings        (batch, seq_len, emb_dim)
```

## Exercises

- `embeddings1.py`: show that an embedding lookup equals a one-hot matrix multiplication.
- `embeddings2.py`: `InputEmbedding`, token embeddings plus learned absolute position embeddings.

## Further information

- [Chapter 2 notebook, sections 2.7 and 2.8](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch02/01_main-chapter-code/ch02.ipynb)
- [Bonus: embedding layers vs linear layers](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch02/03_bonus_embedding-vs-matmul/embeddings-and-linear-layers.ipynb)
