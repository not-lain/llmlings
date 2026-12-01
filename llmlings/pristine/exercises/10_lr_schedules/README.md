# Learning rate schedules

A fixed learning rate is rarely the best choice for training an LLM.
Early in training the weights are random and the gradients are large, so a big step can blow things up.
Linear warmup starts with a tiny learning rate and raises it to the peak over the first steps.
After that, cosine decay lowers it smoothly toward a minimum, so the model can settle into a good solution.
Gradient clipping adds one more safety net: it scales the gradients down whenever their total norm grows too large.
Appendix D of the book adds these "bells and whistles" to the chapter 5 training loop.

```
lr
peak |    /'''--..
     |   /        ''-.
     |  /             '-.
init | /                 '-.__ min
     +-----------------------------> step
       warmup   cosine decay
```

## Exercises

- `schedule1.py`: `lr_at`, the warmup plus cosine schedule as a pure function of the step.
- `schedule2.py`: `train_step`, one optimizer step with a given learning rate and optional gradient clipping.
- `schedule3.py`: `train_with_schedule`, the full training loop that uses both.

## Further information

- [Appendix D notebook, sections D.1 to D.4](https://github.com/rasbt/LLMs-from-scratch/blob/main/appendix-D/01_main-chapter-code/appendix-D.ipynb)
- [Bonus: learning rate schedulers](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/04_learning_rate_schedulers/README.md)
