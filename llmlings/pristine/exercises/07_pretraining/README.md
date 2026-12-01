# Pretraining

An untrained GPT model outputs random text.
Pretraining teaches it to predict the next token, using the input and target windows from topic 03.
The loss is the cross-entropy between the model's logits and the true next tokens, averaged over every position.
Perplexity is the exponential of that loss.
A perplexity of N means the model is as unsure as if it picked among N tokens at random.
The training loop is the usual PyTorch one: compute the loss, call backward, step the optimizer, and check the validation loss now and then.

```
logits  (batch, T, vocab)  --flatten(0, 1)-->  (batch*T, vocab)
targets (batch, T)         --flatten()----->   (batch*T,)
loss = cross_entropy(logits, targets)
```

## Exercises

- `pretraining1.py`: the next-token cross-entropy loss of one batch.
- `pretraining2.py`: the average loss over a data loader.
- `pretraining3.py`: turn a loss into a perplexity.
- `pretraining4.py`: `train_model_simple`, a training loop that tracks train and validation losses.

## Further information

- [Chapter 5 notebook, sections 5.1 and 5.2](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/01_main-chapter-code/ch05.ipynb)
- [The finished training script](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/01_main-chapter-code/gpt_train.py)
- [Bonus: pretraining on Project Gutenberg](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/03_bonus_pretraining_on_gutenberg/README.md)
