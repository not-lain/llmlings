# Mixture of experts

A mixture-of-experts (MoE) layer replaces the single feed forward network in a transformer block with many smaller "experts".
A small linear router scores the experts for each token and sends the token to its top k.
The output is the sum of those experts' outputs, weighted by the router's softmax over the k chosen scores.
So the model can store many more parameters, but each token only uses a few of them.
That is why MoE models list two sizes: total parameters and active parameters.

```
token x (emb_dim) -> gate -> scores (num_experts)   e.g. 8 experts, k = 2
                    top-2: experts 3 and 6, probs 0.7 and 0.3
out = 0.7 * expert3(x) + 0.3 * expert6(x)            the other 6 experts are skipped
```

## Exercises

- `moe1.py`: count the total and the active parameters of an MoE layer.
- `moe2.py`: `route`, top-k expert selection with a softmax over the chosen scores.
- `moe3.py`: `MoEFeedForward`, a sparse layer of SwiGLU experts that runs each token only through its chosen experts.

## Further information

- [MoE README](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/07_moe/README.md)
- [GPT with a regular feed forward layer](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/07_moe/gpt_with_kv_ffn.py)
- [The same model with MoE (class MoEFeedForward)](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/07_moe/gpt_with_kv_moe.py)
- [MoE memory estimator](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/07_moe/memory_estimator_moe.py)
- [Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer (Shazeer et al., 2017)](https://arxiv.org/abs/1701.06538)
