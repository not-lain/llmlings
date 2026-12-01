"""Command line entry point: `uv run llmlings [command]`."""

import argparse

from . import core


def cmd_watch(steps, args):
    from .watch import Watch

    Watch(steps).run()


def cmd_list(steps, args):
    state = core.State.load()
    current = state.current_step(steps)
    for s in steps:
        mark = "done" if s.key in state.done else "    "
        arrow = "  <- current" if current and s.key == current.key else ""
        print(f"[{mark}] {s.exercise:<22} task {s.task}  {s.title}{arrow}")
    print(f"\n{len(state.done)}/{len(steps)} tasks done")


def cmd_hint(steps, args):
    step = core.State.load().current_step(steps)
    if step is None:
        print("Everything is done. No hints needed!")
        return
    print(f"{step.exercise} task {step.task}: {step.title}\n\n{step.hint}")


def cmd_run(steps, args):
    exercise = core.find_exercise(steps, args.exercise)
    raise SystemExit(0 if core.run_exercise(exercise) else 1)


def cmd_check_all(steps, args):
    state = core.State.load()
    state.done = core.check_all(steps)
    newly = []
    for name in core.exercise_names(steps):
        if name not in state.unlocked and state.exercise_complete(steps, name):
            core.unlock_solution(name)
            state.unlocked.add(name)
            newly.append(name)
    state.save()
    print(f"{len(state.done)}/{len(steps)} tasks pass.")
    for name in newly:
        print(f"Solution unlocked: solutions/{name}.py")


def cmd_reset(steps, args):
    exercise = core.find_exercise(steps, args.exercise)
    if not args.yes:
        answer = input(f"Reset exercises/{exercise}.py to the original stub? Your code will be lost. [y/N] ")
        if answer.strip().lower() != "y":
            print("Cancelled.")
            return
    core.reset_exercise(exercise)
    state = core.State.load()
    state.done -= {s.key for s in steps if s.exercise == exercise}
    state.save()
    print(f"Reset exercises/{exercise}.py")


def cmd_pack(steps, args):
    files = core.pack_solutions(args.src)
    print(f"Packed {len(files)} solutions into {core.SOLUTIONS_ZIP.relative_to(core.ROOT)}")


def cmd_unpack(steps, args):
    dest = core.extract_all_solutions(args.dest)
    print(f"Extracted every solution to {dest} (spoilers!)")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="llmlings", description="Rustlings-style runner for the LLM exercises.")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("watch", help="interactive mode (default)")
    sub.add_parser("list", help="show progress for every task")
    sub.add_parser("hint", help="print the hint for the current task")
    p = sub.add_parser("run", help="run all tests of one exercise, e.g. `run ex05`")
    p.add_argument("exercise")
    sub.add_parser("check-all", help="run every test and update progress")
    p = sub.add_parser("reset", help="restore an exercise file to its original stub")
    p.add_argument("exercise")
    p.add_argument("-y", "--yes", action="store_true", help="do not ask for confirmation")
    p = sub.add_parser("pack", help="(maintainers) pack a folder of solutions into the vault")
    p.add_argument("src")
    p = sub.add_parser("unpack", help="(maintainers) extract every solution to a folder")
    p.add_argument("dest")

    args = parser.parse_args(argv)
    handlers = {
        None: cmd_watch, "watch": cmd_watch, "list": cmd_list, "hint": cmd_hint, "run": cmd_run,
        "check-all": cmd_check_all, "reset": cmd_reset, "pack": cmd_pack, "unpack": cmd_unpack,
    }
    try:
        handlers[args.command](core.load_steps(), args)
    except KeyboardInterrupt:
        print()
