# llmlings

Small exercises that get you building a GPT-style LLM from scratch, in the style of [rustlings](https://github.com/rust-lang/rustlings): tokenizer, attention, the GPT model, pretraining, finetuning, and modern pieces like the KV cache, RoPE, grouped-query attention, and mixture of experts.

The exercises follow the book code in [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) ("Build a Large Language Model From Scratch", Sebastian Raschka).

## Setup

```bash
git clone https://github.com/not-lain/llmlings.git
cd llmlings
uv sync
```

`uv sync` also installs the book's reference code ([llms-from-scratch](https://pypi.org/project/llms-from-scratch/) on PyPI), which the tests compare your code against. No GPU is needed.

## Getting started

```bash
uv run llmlings
```

llmlings walks you through 70 exercises in order. Open the file it names in your editor, keep the terminal next to it, and work on the code marked `TODO`. Every time you save, it reruns the tests at the bottom of that file. When they pass, press `n` for the next exercise.

| Key | Action |
|-----|--------|
| `n` | next exercise (once the current one passes) |
| `h` | show or hide a hint |
| `l` | list every exercise: arrows or `j`/`k` to move, `c` to continue there, `x` to reset it |
| `r` | rerun now |
| `c` | check all exercises and update progress |
| `x` | reset the current exercise to its original state (asks first) |
| `q` | quit (progress is saved in `.llmlings-state.txt`) |

The same as plain commands: `uv run llmlings list`, `hint`, `run [name]`, `check-all`, `reset <name>`.

## How it is organized

```
exercises/
  00_intro/            how llmlings works, plus a PyTorch warm-up
  01_tokenization/     each topic has a README.md with the idea and what to read
    README.md
    tokenizer1.py      one small exercise per file, tests at the bottom
  ...
  17_moe/
  quizzes/             five quizzes that combine the topics before them
solutions/             mirrors exercises/; each file fills in when you pass that exercise
info.toml              exercise order and hints
```

- **Each exercise is one concept.** Code from earlier exercises that a file needs is included under "Given", so every file works on its own.
- **Solutions stay hidden until you pass.** Until then, each file in `solutions/` is a placeholder. The real solutions are packed in `llmlings/solutions.zip`, so they stay out of sight and out of search results. It is a zip, not a safe.
- **Your work stays yours.** `exercises/`, `solutions/`, and your progress are created on your machine the first time you run llmlings and are not tracked by git, so a fresh clone always starts unsolved.
- **The tests compare with the book.** Most tests build your module and the book's module with the same tiny config, copy the weights across, and compare the outputs. That is why the docstrings ask for specific attribute names (`W_query`, `out_proj`, `trf_blocks`, ...).

You can also run the tests directly: `uv run pytest exercises/05_attention/attention3.py`.

## For maintainers

```bash
uv run llmlings verify        # every solution passes, every stub fails only with NotImplementedError
uv run pytest llmlings/tests  # tests for the runner itself
uv run llmlings unpack DIR    # extract all solutions to edit them, then:
uv run llmlings pack DIR      # repack them into llmlings/solutions.zip
```

The original exercise files live in `llmlings/pristine/exercises/`. Edit those, then run `verify`.
