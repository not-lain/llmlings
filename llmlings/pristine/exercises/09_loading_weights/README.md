# Loading weights

Pretraining a real GPT-2 takes far more compute than a laptop has.
OpenAI released the trained weights, though, so you can load them into your own model.
The hard part is bookkeeping, because OpenAI's names and layouts differ from the book's.
GPT-2 stores the query, key and value weights in one fused `c_attn` matrix, so you split it into three.
Its linear weights are also stored transposed compared to `nn.Linear`.
A shape check on every assignment catches mistakes early, instead of leaving you with a model that quietly outputs nonsense.

```
c_attn weight (emb_dim, 3*emb_dim)  --split-->  q, k, v, each (emb_dim, emb_dim)
nn.Linear.weight is (out, in), so W_query.weight gets q.T
```

## Exercises

- `weights1.py`: `assign`, which checks the shape before it turns an array into a parameter.
- `weights2.py`: split the fused `c_attn` weight or bias into query, key and value.
- `weights3.py`: `load_weights_into_gpt`, which copies a full GPT-2 params dict into the model.

## Further information

- [Chapter 5 notebook, section 5.5](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/01_main-chapter-code/ch05.ipynb)
- [The GPT-2 download helper](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/01_main-chapter-code/gpt_download.py)
- [Bonus: alternative ways to load the weights](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/02_alternative_weight_loading/README.md)
- [Bonus: memory-efficient weight loading](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/08_memory_efficient_weight_loading/memory-efficient-state-dict.ipynb)
