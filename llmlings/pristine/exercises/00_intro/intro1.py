"""Intro 1: how llmlings works

Read first: nothing yet. This file only teaches the workflow.

Welcome to llmlings! Each exercise is one Python file. Here is the loop:

1. Run `uv run llmlings`. It shows the current exercise and its test output.
2. Open the file it names (this one is exercises/00_intro/intro1.py).
3. Find the code marked TODO and replace `raise NotImplementedError("TODO")`
   with your own code.
4. Save the file. llmlings reruns the tests every time you save.
5. Stuck? Press `h` in llmlings to show a hint. You can also read the tests at
   the bottom of the file: they show exactly what your code must do.
6. When the tests pass, press `n` for the next task. Your solution is unlocked
   in the solutions/ folder, so you can compare it with the reference version.

Replace each `raise NotImplementedError` marked TODO, then save the file.
Check it with `uv run llmlings`, or `uv run pytest exercises/00_intro/intro1.py`.
"""


# ---------------------------------------------------------------------------
# TODO: say hello
# ---------------------------------------------------------------------------


def greet() -> str:
    """Return the string "Hello, LLM!".

    Hint: delete the `raise` line and write a single `return` statement.
    Spelling, capital letters and punctuation all matter.
    """
    raise NotImplementedError("TODO")


# =============================================================================
# Tests: these check your code. Read them if you are stuck, but don't edit them.
# =============================================================================


def test_greet_returns_a_string():
    assert isinstance(greet(), str)


def test_greet_message():
    assert greet() == "Hello, LLM!"
