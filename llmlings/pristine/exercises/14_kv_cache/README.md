# KV cache

When the model generates text, each new token needs the keys and values of every earlier token.
Without a cache, the model recomputes all of them at every step, so most of the work is repeated.
A KV cache stores the keys and values once and appends one new row per step.
After the prompt is processed, the model only feeds in the newest token.
The model also has to track the current position, for the position embedding and for the causal mask.

```
step 1 (prompt):  x (b, 4, d)  -> cache_k (b, heads, 4, head_dim)
step 2:           x (b, 1, d)  -> cache_k (b, heads, 5, head_dim)
step 3:           x (b, 1, d)  -> cache_k (b, heads, 6, head_dim)
queries cover only the new token, keys cover the whole cache:
scores (b, heads, 1, 6)
```

## Exercises

- `kvcache1.py`: `MultiHeadAttention` that caches keys and values and slices the mask from the current position.
- `kvcache2.py`: a `GPTModel` that tracks the current position and can reset its cache.
- `kvcache3.py`: `generate_text_simple_cached`, greedy generation that feeds one token at a time once the cache is filled.

## Further information

- [KV cache README](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/03_kv-cache/README.md)
- [The chapter 4 model, without a cache](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/03_kv-cache/gpt_ch04.py)
- [The same model with a KV cache (look for "NEW")](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/03_kv-cache/gpt_with_kv_cache.py)
- [An optimized KV cache version](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/03_kv-cache/gpt_with_kv_cache_optimized.py)
