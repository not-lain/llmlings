# LoRA

Finetuning every weight of a large model is slow and needs a lot of memory.
LoRA (low-rank adaptation) freezes the original weights and learns a small update next to each linear layer instead.
The update is the product of two thin matrices, A and B, with a small rank r.
B starts at zero, so at first the model behaves exactly like the original.
Only A and B are trained, which is often well under 1% of the parameters.

```
x (.., in_dim) --> linear (frozen W) ----------------------> (+) --> out (.., out_dim)
            \--> A (in_dim, r) --> B (r, out_dim) * alpha/r --/
```

## Exercises

- `lora1.py`: `LoRALayer`, the low-rank update `(alpha / rank) * x @ A @ B`.
- `lora2.py`: `LinearWithLoRA`, which adds a LoRA update to an existing `nn.Linear`.
- `lora3.py`: `replace_linear_with_lora`, which swaps every `nn.Linear` in a model, recursively.
- `lora4.py`: freeze the base model, add LoRA, and count the parameters that are still trainable.

## Further information

- [Appendix E notebook, sections E.1 and E.4](https://github.com/rasbt/LLMs-from-scratch/blob/main/appendix-E/01_main-chapter-code/appendix-E.ipynb)
- [Appendix E README](https://github.com/rasbt/LLMs-from-scratch/blob/main/appendix-E/README.md)
- [LoRA: Low-Rank Adaptation of Large Language Models (Hu et al., 2021)](https://arxiv.org/abs/2106.09685)
