# Grouped-query attention

With a KV cache, memory becomes the bottleneck: every layer stores a key and a value for every head and every token.
Grouped-query attention (GQA) shrinks this by letting a group of query heads share one key/value head.
The queries keep their full number of heads, so the model loses little quality.
The cache gets smaller by a factor of `num_heads / num_kv_groups`.
Llama 3, Qwen3 and many other recent models use GQA.

```
MHA:  Q1 Q2 Q3 Q4 Q5 Q6 Q7 Q8      GQA (2 groups):  Q1 Q2 Q3 Q4   Q5 Q6 Q7 Q8
      K1 K2 K3 K4 K5 K6 K7 K8                        \  |  |  /    \  |  |  /
                                                        K1             K2
keys stored: (b, 8, T, head_dim)    keys stored: (b, 2, T, head_dim)
```

## Exercises

- `gqa1.py`: compute how many bytes the KV cache needs, for MHA and for GQA.
- `gqa2.py`: `expand_kv`, which repeats each key/value head for its group of query heads.
- `gqa3.py`: `GroupedQueryAttention` with RoPE, matching the Llama 3 version.

## Further information

- [GQA README](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/04_gqa/README.md)
- [GPT with a KV cache and MHA](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/04_gqa/gpt_with_kv_mha.py)
- [The same model with GQA](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/04_gqa/gpt_with_kv_gqa.py)
- [KV cache memory estimator](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/04_gqa/memory_estimator_gqa.py)
- [GQA: Training Generalized Multi-Query Transformer Models (Ainslie et al., 2023)](https://arxiv.org/abs/2305.13245)
