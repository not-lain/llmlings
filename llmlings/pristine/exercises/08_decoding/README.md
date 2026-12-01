# Decoding

Greedy decoding always picks the most likely token, so the output is the same every time and often repeats itself.
Decoding strategies add controlled randomness.
Temperature divides the logits before the softmax.
Below 1 it makes the distribution sharper, and above 1 it makes it flatter.
Top-k keeps only the k most likely tokens and sets the rest to minus infinity, so very unlikely tokens are never picked.
An end-of-sequence id lets generation stop early.

```
logits         [4.0, 2.0, 1.0, 0.5]
top-k (k=2)    [4.0, 2.0, -inf, -inf]
probs = softmax(logits / temperature), then sample with torch.multinomial
```

## Exercises

- `decoding1.py`: softmax with temperature scaling.
- `decoding2.py`: top-k filtering of the logits.
- `decoding3.py`: `generate`, with temperature, top-k and an optional end-of-sequence id.

## Further information

- [Chapter 5 notebook, section 5.3](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/01_main-chapter-code/ch05.ipynb)
- [The finished generation script](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/01_main-chapter-code/gpt_generate.py)
- [Chapter 5 exercise solutions](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/01_main-chapter-code/exercise-solutions.ipynb)
