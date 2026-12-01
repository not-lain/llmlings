# My llmlings

Your workspace for [llmlings](https://github.com/not-lain/llmlings): exercises for building an LLM from scratch.

```bash
uv run llmlings
```

The first run installs PyTorch and the other dependencies into `.venv/`, so it takes a minute.
After that, open the file llmlings names, fix the code marked `TODO`, and save.
Press `h` for a hint and `n` for the next exercise.

- `exercises/`: your code. Each topic folder has a README with the idea and what to read.
- `solutions/`: each file fills in when you pass that exercise.
- `.llmlings-state.txt`: your progress.

To reset an exercise: `uv run llmlings reset <name>`. To see every exercise: `uv run llmlings list`.
