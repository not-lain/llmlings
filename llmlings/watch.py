"""Interactive watch mode: rerun the current exercise on save, rustlings style."""

import shutil
from collections.abc import Sequence

from . import core
from .core import Exercise
from .keys import DOWN, ENTER, ESC, UP, RawKeys

GREEN, RED, YELLOW, CYAN, DIM, BOLD, REVERSE, RESET = (
    "\x1b[32m", "\x1b[31m", "\x1b[33m", "\x1b[36m", "\x1b[2m", "\x1b[1m", "\x1b[7m", "\x1b[0m"
)
POLL_SECONDS = 0.5


def clear() -> None:
    # 2J clears the screen, 3J clears the scrollback so old runs can't be scrolled back to
    print("\x1b[H\x1b[2J\x1b[3J", end="", flush=True)


def progress_bar(done: int, total: int, width: int = 30) -> str:
    filled = round(width * done / total) if total else 0
    return f"[{GREEN}{'#' * filled}{RESET}{'-' * (width - filled)}] {done}/{total}"


class Watch:
    def __init__(self, exercises: Sequence[Exercise]) -> None:
        self.exercises = exercises
        self.state = core.State.load()
        self.ex: Exercise = self.state.current_exercise(exercises) or exercises[0]
        self.passed = False
        self.output = ""
        self.show_hint = False
        self.message = ""
        self.mtime: float | None = None

    def save(self) -> None:
        self.state.current = self.ex.name
        self.state.save(self.exercises)

    # -- actions ---------------------------------------------------------------
    def set_exercise(self, ex: Exercise) -> None:
        self.ex = ex
        self.show_hint = False
        self.rerun()

    def rerun(self) -> None:
        self.mtime = self._mtime()
        clear()
        print(f"{DIM}Running {self.ex.rel_path} ...{RESET}", flush=True)
        self.passed, self.output = core.run_file(self.ex.path)
        if self.passed:
            self.state.done.add(self.ex.name)
            core.unlock_solution(self.ex)
        self.save()
        self.render()

    def next_exercise(self) -> None:
        nxt = self.state.next_pending(self.exercises, after=self.ex.name)
        if nxt is None:
            self.finished()
            return
        self.message = ""
        self.set_exercise(nxt)

    def check_all(self) -> None:
        clear()
        print(f"{DIM}Running every exercise ...{RESET}", flush=True)
        self.state.done = core.check_all(self.exercises)
        for ex in self.exercises:
            if ex.name in self.state.done:
                core.unlock_solution(ex)
        self.message = f"Check all: {len(self.state.done)}/{len(self.exercises)} exercises pass."
        self.rerun()

    def reset_exercise(self, ex: Exercise, keys: RawKeys) -> bool:
        print(f"\n{YELLOW}Reset exercises/{ex.rel_path} to the original? "
              f"Your code in that file will be lost. (y/n){RESET}", flush=True)
        if keys.get(timeout=3600) != "y":
            self.message = "Reset cancelled."
            return False
        core.reset_exercise(ex)
        self.state.done.discard(ex.name)
        self.save()
        self.message = f"Reset {ex.rel_path}."
        return True

    def finished(self) -> None:
        clear()
        print(f"{GREEN}{BOLD}All {len(self.exercises)} exercises done. You built an LLM from scratch!{RESET}\n")
        print("Every solution is in solutions/. Press l to revisit an exercise or q to quit.")

    # -- screens ---------------------------------------------------------------
    def _mtime(self) -> float | None:
        try:
            return self.ex.path.stat().st_mtime
        except FileNotFoundError:
            return None

    def render(self) -> None:
        clear()
        cols, rows = shutil.get_terminal_size()
        ex = self.ex
        print(progress_bar(len(self.state.done), len(self.exercises)))
        print(f"{BOLD}{ex.title}{RESET}")
        print(f"{DIM}edit: exercises/{ex.rel_path}{RESET}\n")

        footer = []
        if self.show_hint:
            footer += ["", f"{CYAN}Hint:{RESET} {ex.hint}"]
        if self.message:
            footer += ["", self.message]

        if self.passed:
            body = [f"{GREEN}{BOLD}Exercise done!{RESET} Press {BOLD}n{RESET} for the next one.", "",
                    f"Compare with the solution: {BOLD}solutions/{ex.rel_path}{RESET}"]
        else:
            output = [line for line in self.output.rstrip().splitlines()
                      if not line.startswith("!!!!") and line.strip(".FEsx ")]
            room = max(rows - 9 - sum(len(f) // cols + 1 for f in footer), 5)
            if len(output) > room:
                output = output[: room - 1] + [f"{DIM}... ({len(output) - room + 1} more lines){RESET}"]
            body = [f"{RED}Not passing yet.{RESET} Save the file to rerun.", ""] + output
            if tip := core.explain(self.output):
                body += ["", f"{YELLOW}{tip}{RESET}"]
        print("\n".join(body + footer))
        print(f"\n{DIM}n next  h hint  l list  r rerun  c check all  x reset  q quit{RESET}", flush=True)

    def list_screen(self, keys: RawKeys) -> None:
        """Returns when the user leaves the list. Choosing an exercise switches to it."""
        index = next((i for i, e in enumerate(self.exercises) if e.name == self.ex.name), 0)
        message = ""
        while True:
            clear()
            _, rows = shutil.get_terminal_size()
            height = max(rows - 4, 5)
            top = min(max(index - height // 2, 0), max(len(self.exercises) - height, 0))
            print(f"{BOLD}Exercises{RESET}  {progress_bar(len(self.state.done), len(self.exercises))}")
            for i in range(top, min(top + height, len(self.exercises))):
                e = self.exercises[i]
                mark = f"{GREEN}done{RESET}" if e.name in self.state.done else f"{DIM}....{RESET}"
                line = f" {mark}  {e.rel_path:<38} {e.title}"
                if e.name == self.ex.name:
                    line += f"  {CYAN}<- current{RESET}"
                print(f"{REVERSE}{line}{RESET}" if i == index else line)
            print(f"\n{DIM}up/down or j/k move  c/enter continue here  x reset  esc/q back{RESET}  {message}",
                  flush=True)

            key = keys.get(timeout=3600)
            if key in (UP, "k"):
                index = max(index - 1, 0)
            elif key in (DOWN, "j"):
                index = min(index + 1, len(self.exercises) - 1)
            elif key in ("c", ENTER):
                self.message = ""
                self.set_exercise(self.exercises[index])
                return
            elif key == "x":
                self.reset_exercise(self.exercises[index], keys)
                message = self.message
            elif key in (ESC, "q", "l"):
                self.render()
                return

    # -- main loop -------------------------------------------------------------
    def run(self) -> None:
        with RawKeys() as keys:
            self.rerun()
            while True:
                key = keys.get(timeout=POLL_SECONDS)
                if key is None:
                    if self._mtime() != self.mtime:
                        self.message = ""
                        self.rerun()
                elif key == "q":
                    clear()
                    print("Progress saved. Run `uv run llmlings` to pick up where you left off.")
                    return
                elif key == "n":
                    if self.passed:
                        self.next_exercise()
                    else:
                        self.message = f"{YELLOW}Finish this exercise first, or press l to jump elsewhere.{RESET}"
                        self.render()
                elif key == "h":
                    self.show_hint = not self.show_hint
                    self.render()
                elif key == "r":
                    self.rerun()
                elif key == "c":
                    self.check_all()
                elif key == "l":
                    self.list_screen(keys)
                elif key == "x":
                    if self.reset_exercise(self.ex, keys):
                        self.rerun()
                    else:
                        self.render()
