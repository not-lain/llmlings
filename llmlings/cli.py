"""Command line entry point: `uv run llmlings [command]`."""

import argparse
from collections.abc import Callable, Sequence

from .core import Exercise

from . import core


def cmd_watch(exercises: Sequence[Exercise], args: argparse.Namespace) -> None:
    from .watch import Watch

    Watch(exercises).run()


def cmd_list(exercises: Sequence[Exercise], args: argparse.Namespace) -> None:
    state = core.State.load()
    current = state.current_exercise(exercises)
    for ex in exercises:
        mark = "done" if ex.name in state.done else "    "
        arrow = "  <- current" if current and ex.name == current.name else ""
        print(f"[{mark}] {ex.rel_path:<38} {ex.title}{arrow}")
    print(f"\n{len(state.done)}/{len(exercises)} exercises done")


def cmd_hint(exercises: Sequence[Exercise], args: argparse.Namespace) -> None:
    state = core.State.load()
    ex = core.find_exercise(exercises, args.exercise) if args.exercise else state.current_exercise(exercises)
    if ex is None:
        print("Everything is done. No hints needed!")
        return
    print(f"{ex.title}\n\n{ex.hint}")


def cmd_run(exercises: Sequence[Exercise], args: argparse.Namespace) -> None:
    state = core.State.load()
    ex = core.find_exercise(exercises, args.exercise) if args.exercise else state.current_exercise(exercises)
    if ex is None:
        print("Everything is done. Name an exercise to run it again, e.g. `run attention3`.")
        return
    passed, output = core.run_file(ex.path)
    print(output)
    if tip := core.explain(output):
        print(tip)
    if passed:
        state.done.add(ex.name)
        core.unlock_solution(ex)
        state.save(exercises)
        print(f"Exercise done! Solution: solutions/{ex.rel_path}")
    raise SystemExit(0 if passed else 1)


def cmd_check_all(exercises: Sequence[Exercise], args: argparse.Namespace) -> None:
    state = core.State.load()
    state.done = core.check_all(exercises)
    for ex in exercises:
        if ex.name in state.done:
            core.unlock_solution(ex)
    state.save(exercises)
    print(f"{len(state.done)}/{len(exercises)} exercises pass.")


def cmd_reset(exercises: Sequence[Exercise], args: argparse.Namespace) -> None:
    ex = core.find_exercise(exercises, args.exercise)
    if not args.yes:
        answer = input(f"Reset exercises/{ex.rel_path} to the original? Your code will be lost. [y/N] ")
        if answer.strip().lower() != "y":
            print("Cancelled.")
            return
    core.reset_exercise(ex)
    state = core.State.load()
    state.done.discard(ex.name)
    state.save(exercises)
    print(f"Reset exercises/{ex.rel_path}")


def cmd_verify(exercises: Sequence[Exercise], args: argparse.Namespace) -> None:
    problems = core.verify(exercises)
    for p in problems:
        print(p)
    print("OK: every solution passes and every stub fails with NotImplementedError." if not problems
          else f"\n{len(problems)} problem(s).")
    raise SystemExit(1 if problems else 0)


def cmd_pack(exercises: Sequence[Exercise], args: argparse.Namespace) -> None:
    files = core.pack_solutions(args.src)
    print(f"Packed {len(files)} solutions into {core.SOLUTIONS_ZIP}")


def cmd_unpack(exercises: Sequence[Exercise], args: argparse.Namespace) -> None:
    dest = core.extract_all_solutions(args.dest)
    print(f"Extracted every solution to {dest} (spoilers!)")


def cmd_init(args: argparse.Namespace) -> None:
    target = core.init_workspace(args.path)
    print(f"Created your llmlings workspace in {target}\n")
    print("Next:")
    print(f"  cd {args.path}")
    print("  uv run llmlings      # the first run installs PyTorch and friends into .venv/")
    print("\nThen open the folder in your editor and start with exercises/00_intro/intro1.py.")


NEEDS_TESTS = {None, "watch", "run", "check-all", "verify"}


def missing_test_dependencies() -> list[str]:
    import importlib.util

    return [m for m in ("pytest", "torch", "tiktoken", "llms_from_scratch") if importlib.util.find_spec(m) is None]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="llmlings", description="Rustlings-style exercises for building an LLM.")
    sub = parser.add_subparsers(dest="command")
    p = sub.add_parser("init", help="create a new workspace folder to work in")
    p.add_argument("path", nargs="?", default="llmlings", help="folder to create (default: ./llmlings)")
    sub.add_parser("watch", help="interactive mode (default)")
    sub.add_parser("list", help="show progress for every exercise")
    p = sub.add_parser("hint", help="print the hint for the current (or a named) exercise")
    p.add_argument("exercise", nargs="?")
    p = sub.add_parser("run", help="run the current (or a named) exercise once, e.g. `run attention3`")
    p.add_argument("exercise", nargs="?")
    sub.add_parser("check-all", help="run every exercise and update progress")
    p = sub.add_parser("reset", help="restore an exercise file to its original state")
    p.add_argument("exercise")
    p.add_argument("-y", "--yes", action="store_true", help="do not ask for confirmation")
    sub.add_parser("verify", help="(maintainers) check every solution passes and every stub fails cleanly")
    p = sub.add_parser("pack", help="(maintainers) pack a solutions-shaped folder into the vault")
    p.add_argument("src")
    p = sub.add_parser("unpack", help="(maintainers) extract every solution to a folder")
    p.add_argument("dest")

    args = parser.parse_args(argv)
    handlers: dict[str | None, Callable[[Sequence[Exercise], argparse.Namespace], None]] = {
        None: cmd_watch, "watch": cmd_watch, "list": cmd_list, "hint": cmd_hint, "run": cmd_run,
        "check-all": cmd_check_all, "reset": cmd_reset, "verify": cmd_verify, "pack": cmd_pack,
        "unpack": cmd_unpack,
    }
    try:
        if args.command == "init":
            return cmd_init(args)
        exercises = core.load_exercises()
        if args.command in ("pack", "unpack"):
            return handlers[args.command](exercises, args)

        root = core.find_workspace()
        if root is None:
            raise SystemExit("This folder is not an llmlings workspace.\n"
                             "Create one with `llmlings init` (or `uvx --from git+https://github.com/not-lain/llmlings "
                             "llmlings init`), then `cd` into it.")
        core.use_workspace(root)
        if args.command in NEEDS_TESTS and (missing := missing_test_dependencies()):
            raise SystemExit(f"Missing {', '.join(missing)}. Run llmlings from inside the workspace with "
                             "`uv run llmlings`, which installs the course dependencies into .venv/.")
        created = core.ensure_workspace(exercises)
        if created and args.command not in (None, "watch"):
            print(f"Created {len(created)} files in exercises/ from the originals.")
        handlers[args.command](exercises, args)
    except KeyboardInterrupt:
        print()
