# Llama parts

Llama models keep GPT's overall shape but swap several parts for newer ones.
RMSNorm replaces LayerNorm: it only rescales by the root mean square, with no mean subtraction and no shift.
The feed forward network becomes SwiGLU, where a SiLU "gate" branch multiplies a second linear branch.
Learned position embeddings are gone.
Instead, rotary position embeddings (RoPE) rotate the queries and keys by an angle that grows with the position.
Then the dot product between two tokens depends only on how far apart they are.
Llama 3.1 also rescales the RoPE frequencies so that the model works on longer contexts.

```
x (b, heads, T, head_dim), split into halves x1, x2
rope(x) = x * cos[t] + cat(-x2, x1) * sin[t]      t = position of each token
```

## Exercises

- `llama1.py`: `RMSNorm`.
- `llama2.py`: `SiLU`, also called swish: `x * sigmoid(x)`.
- `llama3.py`: the SwiGLU `FeedForward` module, `fc3(silu(fc1(x)) * fc2(x))`.
- `llama4.py`: rotary position embeddings, `compute_rope_params` and `apply_rope`.
- `llama5.py`: (bonus) Llama 3.1 RoPE frequency scaling.

## Further information

- [Converting GPT to Llama README](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/07_gpt_to_llama/README.md)
- [Converting GPT to Llama 2](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/07_gpt_to_llama/converting-gpt-to-llama2.ipynb)
- [Converting Llama 2 to Llama 3](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/07_gpt_to_llama/converting-llama2-to-llama3.ipynb)
- [The finished Llama 3 code](https://github.com/rasbt/LLMs-from-scratch/blob/main/pkg/llms_from_scratch/llama3.py)
- [RoFormer: Enhanced Transformer with Rotary Position Embedding (Su et al., 2021)](https://arxiv.org/abs/2104.09864)
