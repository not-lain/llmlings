# GPT model

Now you put the parts together into a full GPT model.
A transformer block wraps multi-head attention and a small feed forward network.
Each of the two has layer normalization in front of it and a shortcut connection around it.
The norms and shortcuts keep training stable when you stack many blocks.
The model is embeddings, a stack of blocks, a final norm, and a linear output head that gives one score (logit) per vocabulary token.
To generate text, you run the model, pick the most likely next token, append it, and repeat.

```
ids -> tok_emb + pos_emb -> dropout
    -> n_layers x [ x = x + att(norm1(x));  x = x + ff(norm2(x)) ]
    -> final_norm -> out_head -> logits (batch, seq_len, vocab_size)
```

## Exercises

- `gpt1.py`: `LayerNorm` and the tanh approximation of `GELU`.
- `gpt2.py`: the `FeedForward` network and a pre-norm `TransformerBlock` with shortcut connections.
- `gpt3.py`: `GPTModel`, from token ids to logits.
- `gpt4.py`: count the model's parameters from the config alone, with and without weight tying.
- `gpt5.py`: `generate_text_simple`, greedy text generation one token at a time.

## Further information

- [Chapter 4 notebook, sections 4.1 to 4.7](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/01_main-chapter-code/ch04.ipynb)
- [The finished GPT model code](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/01_main-chapter-code/gpt.py)
- [Chapter 4 exercise solutions](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/01_main-chapter-code/exercise-solutions.ipynb)
- [Bonus: FLOPs analysis](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/02_performance-analysis/flops-analysis.ipynb)
