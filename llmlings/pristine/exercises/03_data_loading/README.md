# Data loading

An LLM is trained to predict the next token.
So the training data is pairs of token windows: an input chunk, and the same chunk shifted one position to the right as the target.
You get these pairs by sliding a window over the token ids of the whole text.
The stride sets how far the window moves each time, so it controls how much neighboring chunks overlap.
In this topic you use tiktoken's GPT-2 tokenizer, cut the text into windows, and wrap them in a PyTorch `Dataset` and `DataLoader`.

```
token ids: [40, 367, 2885, 1464, 1807, ...]
input:     [40, 367, 2885, 1464]
target:    [367, 2885, 1464, 1807]
```

## Exercises

- `dataloader1.py`: encode text with tiktoken's GPT-2 tokenizer, keeping `<|endoftext|>` as id 50256.
- `dataloader2.py`: cut a token list into (input, target) windows with a given length and stride.
- `dataloader3.py`: `GPTDatasetV1`, a PyTorch `Dataset` of sliding-window samples.
- `dataloader4.py`: `create_dataloader_v1`, which builds a `DataLoader` of batches from raw text.

## Further information

- [Chapter 2 notebook, sections 2.5 and 2.6](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch02/01_main-chapter-code/ch02.ipynb)
- [The data loader on its own](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch02/01_main-chapter-code/dataloader.ipynb)
- [Bonus: data loader intuition](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch02/04_bonus_dataloader-intuition/dataloader-intuition.ipynb)
- [Bonus: an efficient data loader](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch02/07_bonus_efficient-data-loader/efficient-dataloader.ipynb)
