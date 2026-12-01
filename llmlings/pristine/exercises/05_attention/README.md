# Attention

Attention is the heart of a transformer.
It lets every token build its output from the other tokens in the sequence.
Each token gets a query, a key and a value vector.
The dot product of one token's query with another token's key says how much attention to pay to that token.
A softmax turns these scores into weights, and the output is the weighted sum of the values.
GPT uses causal attention: a mask hides future tokens, so the model can't peek at the next word.
Multi-head attention runs several of these in parallel, each in a smaller space, and joins the results.

```
x (T, d_in)  ->  Q, K, V (T, d_out)
scores = Q @ K.T / sqrt(d_k)      (T, T)
causal mask:  1 . . .             "." is set to -inf,
              1 1 . .             so token t only sees tokens 0..t
              1 1 1 .
              1 1 1 1
out = softmax(scores) @ V         (T, d_out)
```

## Exercises

- `attention1.py`: simplified self-attention without trainable weights (scores, weights, context vectors).
- `attention2.py`: `SelfAttention_v2`, scaled dot-product attention with trainable query, key and value weights.
- `attention3.py`: `CausalAttention`, batched attention with a causal mask and dropout.
- `attention4.py`: `MultiHeadAttention`, which splits one set of projections into several heads.

## Further information

- [Chapter 3 notebook, sections 3.3 to 3.6](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch03/01_main-chapter-code/ch03.ipynb)
- [Multi-head attention on its own](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch03/01_main-chapter-code/multihead-attention.ipynb)
- [Bonus: efficient multi-head attention implementations](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch03/02_bonus_efficient-multihead-attention/mha-implementations.ipynb)
- [Bonus: understanding PyTorch buffers](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch03/03_understanding-buffers/understanding-buffers.ipynb)
- [Attention Is All You Need (Vaswani et al., 2017)](https://arxiv.org/abs/1706.03762)
