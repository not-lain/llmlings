# Classification finetuning

A pretrained GPT model already knows a lot about language.
Classification finetuning reuses that knowledge for a narrow task, here telling spam text messages from normal ones ("ham").
You replace the output head, which scores 50,257 tokens, with a small one that scores just the classes.
Only the last transformer block, the final norm and the new head are trained, and the rest stays frozen.
Because of the causal mask, only the last token has seen the whole text.
So the prediction comes from the logits at the last position.
The texts have different lengths, so each one is padded with `<|endoftext|>` to a common length.

```
ids (batch, T) -> GPT body -> (batch, T, emb_dim)
               -> new out_head -> (batch, T, num_classes)
               -> [:, -1, :]   -> (batch, num_classes)   last token only
```

## Exercises

- `classification1.py`: balance the spam and ham classes, then split the data into train, validation and test sets.
- `classification2.py`: `SpamDataset`, which tokenizes, truncates and pads every text.
- `classification3.py`: turn a `GPTModel` into a classifier by freezing it and swapping the output head.
- `classification4.py`: the last-token loss of a batch and the accuracy over a data loader.
- `classification5.py`: `classify_text`, which labels a single message as spam or not spam.

## Further information

- [Chapter 6 notebook, sections 6.2 to 6.6 and 6.8](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch06/01_main-chapter-code/ch06.ipynb)
- [The finished finetuning script](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch06/01_main-chapter-code/gpt_class_finetune.py)
- [Bonus: additional experiments](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch06/02_bonus_additional-experiments/README.md)
- [Bonus: IMDb movie review classification](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch06/03_bonus_imdb-classification/README.md)
