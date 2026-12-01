# LLM from scratch: exercises

Graded, fill-in-the-blank exercises that walk through building, training, and finetuning a GPT-style LLM, then upgrading it with modern architecture pieces. They follow the book code in `../LLMs-from-scratch` ("Build a Large Language Model From Scratch", Sebastian Raschka).

## Setup

Dependencies are managed with [uv](https://docs.astral.sh/uv/). From this folder:

```bash
uv sync
```

This creates `.venv/` with everything in `pyproject.toml`. Prefix commands with `uv run`, or activate the venv (`source .venv/Scripts/activate` in Git Bash). In VS Code, pick `.venv` as the interpreter.

No downloads and no GPU are needed. The tests import the book's reference implementation straight from `../LLMs-from-scratch/pkg`, so keep both folders side by side.

## Quick start: `uv run llmlings`

`llmlings` works like [rustlings](https://github.com/rust-lang/rustlings): it walks you through all 63 tasks in order, reruns the current task each time you save its file, and keeps track of your progress.

```bash
uv run llmlings
```

Open the file it names in your editor (keep the terminal next to it), make the failing test pass, save, and press `n` for the next task.

| Key | Action |
|-----|--------|
| `n` | next task (once the current one passes) |
| `h` | show or hide a hint |
| `l` | list every task: move with arrows or `j`/`k`, `c` to jump there, `x` to reset that exercise |
| `r` | rerun now |
| `c` | check all: run every test and update progress |
| `x` | reset the current exercise file to its original stub (asks first) |
| `q` | quit (progress is saved in `.llmlings-state.json`) |

The same things as plain commands:

```bash
uv run llmlings list           # progress overview
uv run llmlings hint           # hint for the current task
uv run llmlings run ex05       # run one exercise's tests
uv run llmlings check-all      # rerun everything, update progress
uv run llmlings reset ex05     # restore exercises/ex05_attention.py
```

**Solutions are hidden until you earn them.** They are packed into `llmlings/solutions.zip`. Each time a task passes, its solution is added to `solutions/exNN_*.py` (a separate folder, like rustlings), so you can compare it with your code right away. Tasks you have not solved yet show up there as locked placeholders. (It is a zip, not a safe: it only keeps answers out of sight and out of search results.)

## Layout

```
exercises/   your files: stubs with TODOs (edit these). Created on first run, not tracked by git
solutions/   solutions appear here task by task as you pass them
tests/       graded checks, one file per exercise
info.toml    exercise order, task titles, and hints
llmlings/    the runner, the original stubs (pristine/, used to create and reset exercises/), and the solution zip
data/        the-verdict.txt (the book's small training text)
```

## Running tests by hand

`llmlings` is a wrapper around pytest, so you can also run the tests directly:

```bash
uv run pytest tests/test_ex05_attention.py           # one exercise
uv run pytest tests/test_ex05_attention.py -k task2_ # one task
uv run pytest                                        # every exercise
uv run pytest --solutions                            # check the hidden solutions (no spoilers shown)
uv run pytest llmlings/tests                         # tests for the runner itself
```

Most tests build your module and the book's module with the same tiny config, copy the weights across, and compare outputs. That is why the docstrings ask for specific attribute names (`W_query`, `out_proj`, `trf_blocks`, ...). Keep those names.

Each exercise stands alone. Later exercises import earlier building blocks from the book's package, so you can skip around.

## Roadmap

| # | Exercise | What you build | Read first |
|---|----------|----------------|------------|
| **Part 1: Data** | | | |
| 01 | `ex01_tokenizer` | regex tokenizer, vocabulary, special tokens | ch02 notebook, 2.2-2.4 |
| 02 | `ex02_bpe` | byte pair encoding trainer, encode/decode | ch02/05_bpe-from-scratch |
| 03 | `ex03_dataloader` | sliding-window dataset and DataLoader | ch02 notebook, 2.5-2.6 |
| 04 | `ex04_embeddings` | token + positional embeddings | ch02 notebook, 2.7-2.8 |
| **Part 2: Model** | | | |
| 05 | `ex05_attention` | self-attention, causal mask, multi-head attention | ch03 |
| 06 | `ex06_gpt_model` | LayerNorm, GELU, transformer block, GPTModel, greedy generation | ch04 |
| **Part 3: Pretraining** | | | |
| 07 | `ex07_pretraining` | loss, perplexity, training loop | ch05, 5.1-5.2 |
| 08 | `ex08_decoding` | temperature, top-k sampling, `generate` | ch05, 5.3 |
| 09 | `ex09_load_weights` | load GPT-2 style weights into your model | ch05, 5.5 |
| 10 | `ex10_lr_schedule` | warmup, cosine decay, gradient clipping | appendix D |
| **Part 4: Finetuning** | | | |
| 11 | `ex11_classification` | padded dataset, classification head, layer freezing | ch06 |
| 12 | `ex12_instruction` | Alpaca prompt format, collate function with `-100` masking | ch07 |
| 13 | `ex13_lora` | LoRA layers and parameter-efficient finetuning | appendix E |
| **Part 5: Modern architecture** | | | |
| 14 | `ex14_kv_cache` | KV cache for fast generation | ch04/03_kv-cache |
| 15 | `ex15_llama_parts` | RMSNorm, SwiGLU, rotary position embeddings (RoPE) | ch05/07_gpt_to_llama |
| 16 | `ex16_gqa` | grouped-query attention, KV memory estimate | ch04/04_gqa |
| 17 | `ex17_moe` | mixture-of-experts feed-forward with top-k routing | ch04/07_moe |

## Tips

- When a comparison test fails, print the shapes first. Most bugs are a wrong `transpose` or `view`.
- After you finish Part 3, train a bigger model for real in `../LLMs-from-scratch/ch05/01_main-chapter-code/gpt_train.py`.
