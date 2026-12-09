# llmlings

Small exercises that get you building a GPT-style LLM from scratch, in the style of [rustlings](https://github.com/rust-lang/rustlings): tokenizer, attention, the GPT model, pretraining, finetuning, and modern pieces like the KV cache, RoPE, grouped-query attention, and mixture of experts.

The exercises follow the book code in [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) ("Build a Large Language Model From Scratch", Sebastian Raschka).

![llmlings demo](assets/llmlings-demo.gif)

## Getting started

You only need [uv](https://docs.astral.sh/uv/getting-started/installation/). It works the same on Linux, macOS, and Windows, and it installs Python for you if needed. No need to clone this repo.

```bash
uvx --from git+https://github.com/not-lain/llmlings llmlings init
cd llmlings
uv run llmlings
```

`llmlings init` creates a `llmlings/` folder with everything you need (pass another name to use a different folder). The first `uv run llmlings` installs PyTorch and the book's reference code ([llms-from-scratch](https://pypi.org/project/llms-from-scratch/)) into `llmlings/.venv/`. No GPU is needed: on Linux it uses the smaller CPU-only build of PyTorch.

Open the `llmlings/` folder in your editor (VS Code picks up `.venv` and the settings in `.vscode/`), keep the terminal next to it, and start with the file llmlings names.

## Working through the exercises

llmlings walks you through 70 exercises in order. Work on the code marked `TODO`. Every time you save, it reruns the tests at the bottom of that file. When they pass, press `n` for the next exercise.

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
- **The tests compare with the book.** Most tests build your module and the book's module with the same tiny config, copy the weights across, and compare the outputs. That is why the docstrings ask for specific attribute names (`W_query`, `out_proj`, `trf_blocks`, ...).
- **The workspace is yours.** Put it under git if you like. llmlings never overwrites your files, except when you ask it to reset an exercise.

You can also run the tests directly: `uv run pytest exercises/05_attention/attention3.py`.

## Contributing

A clone of this repo is itself a workspace, so you can work on llmlings and try it in place:

```bash
git clone https://github.com/not-lain/llmlings.git
cd llmlings
uv run llmlings               # exercises/ and solutions/ are created here and not tracked by git
uv run llmlings verify        # every solution passes, every stub fails only with NotImplementedError
uv run pytest llmlings/tests  # tests for the runner itself
uv run llmlings unpack DIR    # extract all solutions to edit them, then:
uv run llmlings pack DIR      # repack them into llmlings/solutions.zip
```

The original exercises live in `llmlings/pristine/exercises/`, and the order and hints in `llmlings/info.toml`. Edit those, then run `verify`. CI runs the tests and the full `init` flow on Linux, macOS, and Windows.
