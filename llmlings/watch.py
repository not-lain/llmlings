"""Interactive watch mode: rerun the current task on save, rustlings style."""

import shutil

from . import core
from .keys import DOWN, ENTER, ESC, UP, RawKeys

GREEN, RED, YELLOW, CYAN, DIM, BOLD, REVERSE, RESET = (
    "\x1b[32m", "\x1b[31m", "\x1b[33m", "\x1b[36m", "\x1b[2m", "\x1b[1m", "\x1b[7m", "\x1b[0m"
)
POLL_SECONDS = 0.5


def clear():
    print("\x1b[2J\x1b[H", end="", flush=True)


def progress_bar(done, total, width=30):
    filled = round(width * done / total) if total else 0
    return f"[{GREEN}{'#' * filled}{RESET}{'-' * (width - filled)}] {done}/{total}"


class Watch:
    def __init__(self, steps):
        self.steps = steps
        self.state = core.State.load()
        self.step = self.state.current_step(steps) or steps[0]
        self.passed = False
        self.output = ""
        self.show_hint = False
        self.message = ""
        self.mtime = None

    # -- actions -------------------------------------------------------------
    def set_step(self, step):
        self.step = step
        self.state.current = step.key
        self.state.save()
        self.show_hint = False
        self.rerun()

    def rerun(self):
        self.mtime = self._mtime()
        clear()
        print(f"{DIM}Running {self.step.key} ...{RESET}", flush=True)
        self.passed, self.output = core.run_step(self.step)
        if self.passed and self.step.key not in self.state.done:
            self.state.done.add(self.step.key)
            self._maybe_unlock(self.step.exercise)
        self.state.current = self.step.key
        self.state.save()
        self.render()

    def _maybe_unlock(self, exercise):
        if exercise in self.state.unlocked or not self.state.exercise_complete(self.steps, exercise):
            return
        path = core.unlock_solution(exercise)
        self.state.unlocked.add(exercise)
        self.message = f"{GREEN}Exercise complete! Solution unlocked: {path.relative_to(core.ROOT)}{RESET}"

    def next_step(self):
        nxt = self.state.next_pending(self.steps, after=self.step.key)
        if nxt is None:
            self.finished()
            return
        self.message = ""
        self.set_step(nxt)

    def check_all(self):
        clear()
        print(f"{DIM}Running every exercise test ...{RESET}", flush=True)
        self.state.done = core.check_all(self.steps)
        for name in core.exercise_names(self.steps):
            self._maybe_unlock(name)
        self.state.save()
        self.message = f"Check all: {len(self.state.done)}/{len(self.steps)} tasks pass."
        self.rerun()

    def reset_exercise(self, exercise, keys):
        print(f"\n{YELLOW}Reset exercises/{exercise}.py to the original stub? "
              f"Your code in that file will be lost. (y/n){RESET}", flush=True)
        if keys.get(timeout=3600) != "y":
            self.message = "Reset cancelled."
            return False
        core.reset_exercise(exercise)
        self.state.done -= {s.key for s in self.steps if s.exercise == exercise}
        self.state.save()
        self.message = f"Reset {exercise}."
        return True

    def finished(self):
        clear()
        print(f"{GREEN}{BOLD}All {len(self.steps)} tasks done. You built an LLM from scratch!{RESET}\n")
        print("Every solution is unlocked in solutions/. Press l to revisit a task or q to quit.")

    # -- screens ---------------------------------------------------------------
    def _mtime(self):
        try:
            return self.step.exercise_file.stat().st_mtime
        except FileNotFoundError:
            return None

    def render(self):
        clear()
        cols, rows = shutil.get_terminal_size()
        s = self.step
        print(progress_bar(len(self.state.done), len(self.steps)))
        print(f"{BOLD}{s.exercise}  task {s.task}: {s.title}{RESET}")
        print(f"{DIM}edit: exercises/{s.exercise}.py   read: {s.read}{RESET}\n")

        footer = []
        if self.show_hint:
            footer += ["", f"{CYAN}Hint:{RESET} {s.hint}"]
        if self.message:
            footer += ["", self.message]

        if self.passed:
            body = [f"{GREEN}{BOLD}Task done!{RESET} Press {BOLD}n{RESET} for the next task."]
        else:
            output = [line for line in self.output.rstrip().splitlines()
                      if not line.startswith("!!!!") and line.strip(".FEsx ")]
            room = max(rows - 9 - sum(len(f) // cols + 1 for f in footer), 5)
            if len(output) > room:
                output = output[: room - 1] + [f"{DIM}... ({len(output) - room + 1} more lines){RESET}"]
            body = [f"{RED}Not passing yet.{RESET} Save the file to rerun.", ""] + output
        print("\n".join(body + footer))
        print(f"\n{DIM}n next  h hint  l list  r rerun  c check all  x reset exercise  q quit{RESET}", flush=True)

    def list_screen(self, keys):
        """Returns when the user leaves the list. Selecting a task switches to it."""
        index = next((i for i, st in enumerate(self.steps) if st.key == self.step.key), 0)
        message = ""
        while True:
            clear()
            _, rows = shutil.get_terminal_size()
            height = max(rows - 4, 5)
            top = min(max(index - height // 2, 0), max(len(self.steps) - height, 0))
            print(f"{BOLD}Exercises{RESET}  {progress_bar(len(self.state.done), len(self.steps))}")
            for i in range(top, min(top + height, len(self.steps))):
                st = self.steps[i]
                mark = f"{GREEN}done{RESET}" if st.key in self.state.done else f"{DIM}....{RESET}"
                line = f" {mark}  {st.exercise:<22} task {st.task}  {st.title}"
                if st.key == self.step.key:
                    line += f"  {CYAN}<- current{RESET}"
                print(f"{REVERSE}{line}{RESET}" if i == index else line)
            print(f"\n{DIM}up/down or j/k move  c/enter continue here  x reset exercise  esc/q back{RESET}  {message}",
                  flush=True)

            key = keys.get(timeout=3600)
            if key in (UP, "k"):
                index = max(index - 1, 0)
            elif key in (DOWN, "j"):
                index = min(index + 1, len(self.steps) - 1)
            elif key in ("c", ENTER):
                self.message = ""
                self.set_step(self.steps[index])
                return
            elif key == "x":
                self.reset_exercise(self.steps[index].exercise, keys)
                message = self.message
            elif key in (ESC, "q", "l"):
                self.render()
                return

    # -- main loop -------------------------------------------------------------
    def run(self):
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
                        self.next_step()
                    else:
                        self.message = f"{YELLOW}Finish this task first, or press l to jump elsewhere.{RESET}"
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
                    if self.reset_exercise(self.step.exercise, keys):
                        self.rerun()
                    else:
                        self.render()
