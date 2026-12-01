# Instruction finetuning

A pretrained model continues text, but it doesn't follow instructions.
Instruction finetuning trains it on examples of an instruction, an optional input, and the desired response.
Each example is formatted with a fixed prompt template (the Alpaca style), so the model learns where the response starts.
The training objective is still next-token prediction on the whole formatted text.
Examples have different lengths, so a custom collate function pads each batch.
Padding tokens in the targets are set to -100, which `cross_entropy` ignores, so padding adds no loss.
The bonus exercise also masks the prompt, so the loss covers only the response.

```
inputs:  [ prompt tokens ... response tokens ... | 50256 50256 ]
targets: [ shifted by one ...    response ... 50256 | -100 -100 ]
                                             ^ keep one end-of-text, ignore the rest
```

## Exercises

- `instruction1.py`: `format_input`, the Alpaca-style prompt for one entry.
- `instruction2.py`: `InstructionDataset`, which tokenizes the prompt plus the response for every entry.
- `instruction3.py`: `custom_collate_fn`, which pads a batch and builds shifted targets with ignored padding.
- `instruction4.py`: (bonus, book exercise 7.2) `collate_with_prompt_mask`, which also ignores the prompt in the targets.

## Further information

- [Chapter 7 notebook, sections 7.2 to 7.4](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch07/01_main-chapter-code/ch07.ipynb)
- [Chapter 7 exercise solutions (exercise 7.2)](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch07/01_main-chapter-code/exercise-solutions.ipynb)
- [The finished finetuning script](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch07/01_main-chapter-code/gpt_instruction_finetuning.py)
- [Bonus: preference tuning with DPO](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch07/04_preference-tuning-with-dpo/dpo-from-scratch.ipynb)
