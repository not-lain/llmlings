# llmlings

[![PyPI](https://img.shields.io/pypi/v/llmlings)](https://pypi.org/project/llmlings/)
[![Python](https://img.shields.io/pypi/pyversions/llmlings)](https://pypi.org/project/llmlings/)
[![CI](https://github.com/not-lain/llmlings/actions/workflows/ci.yml/badge.svg)](https://github.com/not-lain/llmlings/actions/workflows/ci.yml)
[![License](https://img.shields.io/pypi/l/llmlings)](https://github.com/not-lain/llmlings/blob/main/LICENSE)
[![Downloads](https://img.shields.io/pypi/dm/llmlings)](https://pypi.org/project/llmlings/)

Small exercises that get you building a GPT-style LLM from scratch, in the style of [rustlings](https://github.com/rust-lang/rustlings): tokenizer, attention, the GPT model, pretraining, finetuning, and modern pieces like the KV cache, RoPE, grouped-query attention, and mixture of experts.

The exercises follow the book code in [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) ("Build a Large Language Model From Scratch", Sebastian Raschka).

![llmlings demo](https://raw.githubusercontent.com/not-lain/llmlings/main/assets/llmlings-demo.gif)

## Getting started

llmlings runs on Linux, macOS, and Windows. You only need [uv](https://docs.astral.sh/uv/getting-started/installation/), which installs Python, PyTorch, and everything else for you. You don't need a GPU, and you don't need to clone this repo: llmlings is [on PyPI](https://pypi.org/project/llmlings/).

### 1. Create your workspace

```bash
uvx llmlings init
```

This creates a `llmlings/` folder with the exercises, a `solutions/` folder that fills in as you go, and the course dependencies. Pass a name to use a different folder, for example `uvx llmlings init my-llm`.

### 2. Start the course

```bash
cd llmlings
uv run llmlings
```

The first run takes a minute: it installs PyTorch and the book's reference code ([llms-from-scratch](https://pypi.org/project/llms-from-scratch/)) into `llmlings/.venv/`. On Linux it uses the smaller CPU-only build of PyTorch.

### 3. Solve your first exercise

Open the `llmlings/` folder in your editor (VS Code picks up `.venv` and the settings in `.vscode/`) and keep the terminal next to it. Open `exercises/00_intro/intro1.py`, replace the `raise NotImplementedError("TODO")` line, and save. llmlings reruns the tests right away. When they pass, press `n` for the next exercise.

### Coming back later

Your progress is saved in the workspace. To pick up where you left off:

```bash
cd llmlings
uv run llmlings
```

To update to the latest llmlings, run `uv lock --upgrade-package llmlings` inside the workspace. Your code in `exercises/` is never touched.

## Working through the exercises

llmlings walks you through 70 exercises in order. Work on the code marked `TODO`. Every time you save, it clears the terminal and reruns the tests at the bottom of that file, so you only ever see the latest result. When they pass, press `n` for the next exercise.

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

## Your workspace

```
llmlings/
  exercises/
    00_intro/            how llmlings works, plus a PyTorch warm-up
    01_tokenization/     each topic has a README.md with the idea and what to read
      README.md
      tokenizer1.py      one small exercise per file, tests at the bottom
    ...
    17_moe/
    quizzes/             five quizzes that combine the topics before them
  solutions/             mirrors exercises/; each file fills in when you pass that exercise
  pyproject.toml         the course dependencies, installed by `uv run`
```

- **Each exercise is one concept.** Code from earlier exercises that a file needs is included under "Given", so every file works on its own.
- **Solutions stay hidden until you pass.** Until then, each file in `solutions/` is a placeholder. The real solutions ship zipped inside the llmlings package, so they stay out of sight and out of search results. It is a zip, not a safe.
- **Type hints tell you what goes in and out.** Every function you write has typed parameters and a return type, for example `def reshape_and_transpose(x: torch.Tensor, rows: int, cols: int) -> torch.Tensor`. The docstring explains the shapes.
- **The tests compare with the book.** Most tests build your module and the book's module with the same tiny config, copy the weights across, and compare the outputs. That is why the docstrings ask for specific attribute names (`W_query`, `out_proj`, `trf_blocks`, ...).
- **The workspace is yours.** Put it under git if you like. llmlings never overwrites your files, except when you ask it to reset an exercise.

You can also run the tests directly: `uv run pytest exercises/05_attention/attention3.py`.

## Contributing

See [CONTRIBUTING.md](https://github.com/not-lain/llmlings/blob/main/CONTRIBUTING.md) for how to set up a clone, edit or add exercises, and run the checks.
