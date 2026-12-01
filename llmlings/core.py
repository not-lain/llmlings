"""Exercise list, progress state, test running, and the solution vault."""

import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGE_DIR = ROOT / "llmlings"
INFO_FILE = ROOT / "info.toml"
STATE_FILE = ROOT / ".llmlings-state.json"
PRISTINE_DIR = PACKAGE_DIR / "pristine"
SOLUTIONS_ZIP = PACKAGE_DIR / "solutions.zip"
UNLOCKED_DIR = ROOT / "solutions"


@dataclass(frozen=True)
class Step:
    exercise: str
    task: int
    title: str
    hint: str
    read: str

    @property
    def key(self):
        return f"{self.exercise}:task{self.task}"

    @property
    def exercise_file(self):
        return ROOT / "exercises" / f"{self.exercise}.py"

    @property
    def test_file(self):
        return ROOT / "tests" / f"test_{self.exercise}.py"


def load_steps(info_file=INFO_FILE):
    with open(info_file, "rb") as f:
        info = tomllib.load(f)
    return [
        Step(ex["name"], t["id"], t["title"], t["hint"].strip(), ex["read"])
        for ex in info["exercises"]
        for t in ex["tasks"]
    ]


def exercise_names(steps):
    return list(dict.fromkeys(s.exercise for s in steps))


def find_exercise(steps, query):
    """Resolve 'ex05', '5' or 'ex05_attention' to a full exercise name."""
    names = exercise_names(steps)
    if query.isdigit():
        query = f"ex{int(query):02d}"
    matches = [n for n in names if n == query or n.startswith(query + "_")]
    if len(matches) != 1:
        raise SystemExit(f"Unknown exercise {query!r}. Choose from: {', '.join(names)}")
    return matches[0]


# ---------------------------------------------------------------------------
# Progress
# ---------------------------------------------------------------------------
@dataclass
class State:
    current: str | None = None
    done: set = field(default_factory=set)
    unlocked: set = field(default_factory=set)

    @classmethod
    def load(cls, path=STATE_FILE):
        if not path.exists():
            return cls()
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(data.get("current"), set(data.get("done", [])), set(data.get("unlocked", [])))

    def upgrade(self, steps):
        """Older versions unlocked whole exercises; expand those names to their task keys."""
        legacy = {u for u in self.unlocked if ":" not in u}
        self.unlocked -= legacy
        self.unlocked |= {s.key for s in steps if s.exercise in legacy}
        return self

    def save(self, path=STATE_FILE):
        data = {"current": self.current, "done": sorted(self.done), "unlocked": sorted(self.unlocked)}
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def current_step(self, steps):
        for s in steps:
            if s.key == self.current:
                return s
        return self.next_pending(steps)

    def next_pending(self, steps, after=None):
        """First step not done, searching from just after `after` and wrapping around."""
        keys = [s.key for s in steps]
        start = keys.index(after) + 1 if after in keys else 0
        for s in steps[start:] + steps[:start]:
            if s.key not in self.done:
                return s
        return None

    def exercise_complete(self, steps, exercise):
        return all(s.key in self.done for s in steps if s.exercise == exercise)


# ---------------------------------------------------------------------------
# Running tests
# ---------------------------------------------------------------------------
def solutions_mode():
    return os.environ.get("LLMLINGS_TARGET") == "solutions"


def _pytest_cmd(*args):
    cmd = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--no-header", *args]
    if solutions_mode():
        cmd.append("--solutions")
    return cmd


def run_step(step):
    """Run one task's tests. Returns (passed, output)."""
    cmd = _pytest_cmd(str(step.test_file), "-k", f"task{step.task}_", "-x", "-q", "--tb=short")
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    # Exit code 5 means no tests were collected, which counts as a failure.
    return proc.returncode == 0, proc.stdout + proc.stderr


def run_exercise(exercise):
    cmd = _pytest_cmd(str(ROOT / "tests" / f"test_{exercise}.py"), "-q", "--tb=short")
    return subprocess.run(cmd, cwd=ROOT).returncode == 0


def check_all(steps):
    """Run every exercise test once. Returns the set of step keys whose tests all pass."""
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "report.xml"
        files = [str(s.test_file) for s in steps]
        cmd = _pytest_cmd(*dict.fromkeys(files), "-q", f"--junitxml={report}")
        subprocess.run(cmd, cwd=ROOT, capture_output=True)
        tree = ET.parse(report)

    failed, seen = set(), set()
    for case in tree.iter("testcase"):
        exercise = case.get("classname", "").rsplit(".", 1)[-1].removeprefix("test_")
        task = case.get("name", "").removeprefix("test_").split("_", 1)[0]
        key = f"{exercise}:{task}"
        seen.add(key)
        if any(child.tag in ("failure", "error", "skipped") for child in case):
            failed.add(key)
    return {s.key for s in steps if s.key in seen and s.key not in failed}


# ---------------------------------------------------------------------------
# Reset and solutions
# ---------------------------------------------------------------------------
def ensure_exercises(exercises_dir=None):
    """Create exercises/ from the original stubs, without touching files that already exist.

    exercises/ is not tracked by git, so a fresh clone starts from unsolved stubs and
    your own work never ends up in the repository. Returns the names of created files.
    """
    exercises_dir = Path(exercises_dir or ROOT / "exercises")
    exercises_dir.mkdir(exist_ok=True)
    (exercises_dir / "__init__.py").touch()
    created = []
    for stub in sorted(PRISTINE_DIR.glob("ex*.py")):
        target = exercises_dir / stub.name
        if not target.exists():
            shutil.copyfile(stub, target)
            created.append(stub.name)
    return created


def reset_exercise(exercise):
    shutil.copyfile(PRISTINE_DIR / f"{exercise}.py", ROOT / "exercises" / f"{exercise}.py")


def _task_of_definitions(exercise):
    """Map each top-level name in the stub to the `# Task N` section it sits in (0 = before Task 1)."""
    src = (PRISTINE_DIR / f"{exercise}.py").read_text(encoding="utf-8")
    headers = [(i + 1, int(m.group(1))) for i, line in enumerate(src.splitlines())
               if (m := re.match(r"# Task (\d+)", line))]
    owner = {}
    for node in ast.parse(src).body:
        task = max((t for ln, t in headers if ln < node.lineno), default=0)
        for name in _defined_names(node):
            owner[name] = task
    return owner


def _defined_names(node):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return [node.name]
    if isinstance(node, ast.Assign):
        return [t.id for t in node.targets if isinstance(t, ast.Name)]
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        return [node.target.id]
    return []


def partial_solution(exercise, unlocked_tasks, titles):
    """Source for solutions/<exercise>.py showing only the unlocked tasks' code."""
    with zipfile.ZipFile(SOLUTIONS_ZIP) as zf:
        src = zf.read(f"{exercise}.py").decode("utf-8")
    tree = ast.parse(src)
    lines = src.splitlines()
    owner = _task_of_definitions(exercise)

    def segment(node):
        start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
        return "\n".join(lines[start - 1:node.end_lineno])

    # Helpers that only exist in the solution belong to the first task that uses them.
    for node in tree.body:
        for name in _defined_names(node):
            if name not in owner:
                users = [owner[n] for other in tree.body for n in _defined_names(other)
                         if n in owner and any(isinstance(x, ast.Name) and x.id == name for x in ast.walk(other))]
                owner[name] = min(users, default=0)

    preamble, by_task = [], {}
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)) or (
            isinstance(node, ast.Expr) and isinstance(getattr(node, "value", None), ast.Constant)
        ):
            preamble.append(segment(node))
            continue
        names = _defined_names(node)
        task = owner.get(names[0], 0) if names else 0
        by_task.setdefault(task, []).append(segment(node))

    header = "\n".join(preamble).replace('"""\nimport', '"""\n\nimport', 1).replace('"""\nfrom', '"""\n\nfrom', 1)
    out = [header] + by_task.get(0, [])
    for task in sorted(titles):
        bar = "# " + "-" * 75
        out.append(f"{bar}\n# Task {task}: {titles[task]}\n{bar}")
        if task in unlocked_tasks:
            out.extend(by_task.get(task, []))
        else:
            out.append(f"# Locked. Pass task {task} to unlock its solution.")
    return "\n\n\n".join(out) + "\n"


def write_solution(steps, exercise, unlocked_keys):
    """Rewrite solutions/<exercise>.py with every unlocked task of that exercise. Returns its path."""
    titles = {s.task: s.title for s in steps if s.exercise == exercise}
    tasks = {s.task for s in steps if s.exercise == exercise and s.key in unlocked_keys}
    UNLOCKED_DIR.mkdir(exist_ok=True)
    target = UNLOCKED_DIR / f"{exercise}.py"
    target.write_text(partial_solution(exercise, tasks, titles), encoding="utf-8")
    return target


def extract_all_solutions(dest):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(SOLUTIONS_ZIP) as zf:
        zf.extractall(dest)
    (dest / "__init__.py").touch()
    return dest


def pack_solutions(src_dir):
    files = sorted(Path(src_dir).glob("ex*.py"))
    if not files:
        raise SystemExit(f"No ex*.py files found in {src_dir}")
    with zipfile.ZipFile(SOLUTIONS_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            zf.write(f, f.name)
    return files


def unlock_tasks(state, steps, keys):
    """Mark task keys as unlocked and rewrite the affected solution files. Returns the new key set."""
    new = set(keys) - state.unlocked
    state.unlocked |= new
    for exercise in dict.fromkeys(k.split(":")[0] for k in sorted(new)):
        write_solution(steps, exercise, state.unlocked)
    return new


def solution_path(exercise):
    return (UNLOCKED_DIR / f"{exercise}.py").relative_to(ROOT)
