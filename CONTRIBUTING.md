# Contributing to llmlings

Thanks for helping out! Bug reports, fixes to exercises or hints, and new exercises are all welcome.

## Setup

You only need [uv](https://docs.astral.sh/uv/getting-started/installation/). A clone of this repo is itself a workspace, so you can work on llmlings and try it in place:

```bash
git clone https://github.com/not-lain/llmlings.git
cd llmlings
uv run llmlings   # exercises/ and solutions/ are created here and not tracked by git
```

## Where things live

| Path | What it is |
|------|------------|
| `llmlings/pristine/exercises/` | the original exercise files that every workspace is created from |
| `llmlings/solutions.zip` | the hidden solutions, one per exercise, with the same paths |
| `llmlings/info.toml` | the exercise order and the hint for each exercise |
| `llmlings/workspace/` | the templates `llmlings init` copies into a new workspace |
| `llmlings/*.py` | the runner: CLI, watch mode, progress, and test running |
| `llmlings/tests/` | tests for the runner |

## Editing exercises

The solutions are zipped so learners don't stumble on them. To change one, unpack them to a folder outside the repo, edit, and pack them back:

```bash
uv run llmlings unpack ../solutions-edit
# edit ../solutions-edit/<dir>/<name>.py
uv run llmlings pack ../solutions-edit
```

Keep each stub in `llmlings/pristine/exercises/` and its solution in sync:

- **Same signatures.** Every function outside the tests has the same parameters, type hints, and return type in both files.
- **Type hints everywhere except `test_*` functions.** Use concrete types a beginner can read (`torch.Tensor`, `list[int]`, `dict[str, int]`, `X | None`). Model config dicts are `dict[str, Any]`.
- **Stubs raise `NotImplementedError("TODO")`** in every part the learner writes, so `verify` can tell an unfinished stub from a broken one.
- **No em dashes** in hints or exercise text. The runner tests reject them in hints.

## Adding an exercise

1. Add the stub to `llmlings/pristine/exercises/<dir>/<name>.py`. The first line of its docstring is the title llmlings shows. Put the tests at the bottom of the file.
2. Add the solution to your unpacked solutions folder at the same path, then `pack` it.
3. Add an `[[exercises]]` entry with `name`, `dir`, and `hint` to `llmlings/info.toml`, in the order learners should do it.
4. A new topic folder also needs a `README.md` explaining the idea and what to read.

## Before you open a pull request

```bash
uv run ty check               # type check the runner
uv run llmlings verify        # every solution passes, every stub fails only with NotImplementedError
uv run pytest llmlings/tests  # tests for the runner, including a full verify in a fresh workspace
```

CI runs the same checks, plus the full `init` flow, on Linux, macOS, and Windows.

## Releasing

Releases go to [PyPI](https://pypi.org/project/llmlings/) through `.github/workflows/publish.yml`, using trusted publishing (no API token).

1. Bump `version` in `pyproject.toml` (for example with `uv version --bump patch`) and merge that to `main`.
2. Create a GitHub release with the tag `v<version>`, for example `v0.1.1`.
3. Publishing the release runs the full CI, checks that the tag matches the version, and uploads the build to PyPI.

Workspaces created by `uvx llmlings init` depend on `llmlings>=<version they were made with>`, so `uv lock --upgrade-package llmlings` inside a workspace picks up a new release.
