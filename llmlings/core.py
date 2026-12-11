"""Exercise list, progress state, test running, and the solution vault."""

import ast
import json
import shutil
import subprocess
import sys
import tempfile
import tomllib
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from typing import Self

StrPath = str | PathLike[str]

# Course content ships inside the package.
PACKAGE_DIR = Path(__file__).resolve().parent
INFO_FILE = PACKAGE_DIR / "info.toml"
TEMPLATES = PACKAGE_DIR / "pristine"       # pristine/exercises/... and pristine/solutions/README.md
SOLUTIONS_ZIP = PACKAGE_DIR / "solutions.zip"
WORKSPACE_TEMPLATE = PACKAGE_DIR / "workspace"
WORKSPACE_MARKER = "# llmlings workspace"   # first line of the workspace's pytest.ini

# The learner's workspace: set by use_workspace() once the CLI has found it.
WORKSPACE: Path
EXERCISES_DIR: Path
SOLUTIONS_DIR: Path
STATE_FILE: Path


def use_workspace(root: StrPath) -> None:
    global WORKSPACE, EXERCISES_DIR, SOLUTIONS_DIR, STATE_FILE
    WORKSPACE = Path(root).resolve()
    EXERCISES_DIR = WORKSPACE / "exercises"
    SOLUTIONS_DIR = WORKSPACE / "solutions"
    STATE_FILE = WORKSPACE / ".llmlings-state.txt"


def find_workspace(start: StrPath | None = None) -> Path | None:
    """The nearest folder, from `start` upward, whose pytest.ini marks it as an llmlings workspace."""
    here = Path(start or Path.cwd()).resolve()
    for folder in (here, *here.parents):
        ini = folder / "pytest.ini"
        if ini.is_file() and WORKSPACE_MARKER in ini.read_text(encoding="utf-8", errors="replace"):
            return folder
    return None


def llmlings_requirement() -> str:
    """How the new workspace should depend on llmlings: the same source this copy came from."""
    from importlib import metadata

    try:
        dist = metadata.distribution("llmlings")
    except metadata.PackageNotFoundError:
        return "llmlings"
    direct = dist.read_text("direct_url.json")
    if direct:
        info = json.loads(direct)
        if "vcs_info" in info:
            rev = info["vcs_info"].get("requested_revision")
            return f"llmlings @ git+{info['url']}" + (f"@{rev}" if rev else "")
        if info.get("url", "").startswith("file:"):
            return f"llmlings @ {info['url']}"
    return f"llmlings>={dist.version}"


def init_workspace(target: StrPath) -> Path:
    """Create a new workspace folder (like `rustlings init`). Returns its path."""
    target = Path(target).resolve()
    if target.exists() and any(target.iterdir()):
        raise SystemExit(f"{target} already exists and is not empty. Choose another folder.")
    target.mkdir(parents=True, exist_ok=True)
    names = {"pyproject.toml.tmpl": "pyproject.toml", "conftest.py.tmpl": "conftest.py",
             "pytest.ini.tmpl": "pytest.ini", "gitignore": ".gitignore", "python-version": ".python-version",
             "README.md": "README.md"}
    for src, dst in names.items():
        text = (WORKSPACE_TEMPLATE / src).read_text(encoding="utf-8")
        if src == "pyproject.toml.tmpl":
            text = text.replace("{llmlings}", llmlings_requirement())
        (target / dst).write_text(text, encoding="utf-8")
    shutil.copytree(WORKSPACE_TEMPLATE / "vscode", target / ".vscode")
    use_workspace(target)
    exercises = load_exercises()
    ensure_workspace(exercises)
    State(current=exercises[0].name).save(exercises)
    return target

PLACEHOLDER = (
    "# DON'T EDIT THIS SOLUTION FILE!\n"
    "# It will be filled in automatically after you finish the exercise.\n"
)


@dataclass(frozen=True)
class Exercise:
    name: str
    dir: str
    hint: str

    @property
    def rel_path(self) -> str:
        return f"{self.dir}/{self.name}.py"

    @property
    def path(self) -> Path:
        return EXERCISES_DIR / self.dir / f"{self.name}.py"

    @property
    def pristine(self) -> Path:
        return TEMPLATES / "exercises" / self.dir / f"{self.name}.py"

    @property
    def solution_path(self) -> Path:
        return SOLUTIONS_DIR / self.dir / f"{self.name}.py"

    @property
    def title(self) -> str:
        doc = ast.get_docstring(ast.parse(self.pristine.read_text(encoding="utf-8"))) or self.name
        return doc.splitlines()[0]


def load_exercises(info_file: StrPath = INFO_FILE) -> list[Exercise]:
    with open(info_file, "rb") as f:
        info = tomllib.load(f)
    return [Exercise(e["name"], e["dir"], e["hint"].strip()) for e in info["exercises"]]


def find_exercise(exercises: Sequence[Exercise], query: str) -> Exercise:
    for ex in exercises:
        if query in (ex.name, ex.rel_path, f"exercises/{ex.rel_path}"):
            return ex
    raise SystemExit(f"Unknown exercise {query!r}. Run `uv run llmlings list` to see every name.")


# ---------------------------------------------------------------------------
# Workspace: exercises/ and solutions/ are created from the templates, never tracked
# ---------------------------------------------------------------------------
def ensure_workspace(exercises: Sequence[Exercise] | None = None) -> list[str]:
    """Create missing exercise files and solution placeholders. Existing files are never touched.

    Returns the relative paths of exercise files that were created.
    """
    exercises = exercises or load_exercises()
    created: list[str] = []
    for src in sorted((TEMPLATES / "exercises").rglob("*")):
        if src.is_file():
            target = EXERCISES_DIR / src.relative_to(TEMPLATES / "exercises")
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, target)
                created.append(target.relative_to(EXERCISES_DIR.parent).as_posix())
    SOLUTIONS_DIR.mkdir(exist_ok=True)
    readme = SOLUTIONS_DIR / "README.md"
    if not readme.exists():
        shutil.copyfile(TEMPLATES / "solutions" / "README.md", readme)
    for ex in exercises:
        if not ex.solution_path.exists():
            ex.solution_path.parent.mkdir(parents=True, exist_ok=True)
            ex.solution_path.write_text(PLACEHOLDER, encoding="utf-8")
    return created


def reset_exercise(ex: Exercise) -> None:
    ex.path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ex.pristine, ex.path)


def unlock_solution(ex: Exercise) -> Path:
    """Replace the placeholder in solutions/ with the real solution from the vault."""
    with zipfile.ZipFile(SOLUTIONS_ZIP) as zf:
        code = zf.read(ex.rel_path)
    ex.solution_path.parent.mkdir(parents=True, exist_ok=True)
    ex.solution_path.write_bytes(code)
    return ex.solution_path


def pack_solutions(src_dir: StrPath) -> list[Path]:
    """Pack a folder shaped like solutions/ (<dir>/<name>.py) into the vault."""
    src_dir = Path(src_dir)
    files = sorted(p for p in src_dir.rglob("*.py"))
    if not files:
        raise SystemExit(f"No .py files found in {src_dir}")
    with zipfile.ZipFile(SOLUTIONS_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            zf.write(f, f.relative_to(src_dir).as_posix())
    return files


def extract_all_solutions(dest: StrPath) -> Path:
    with zipfile.ZipFile(SOLUTIONS_ZIP) as zf:
        zf.extractall(dest)
    return Path(dest)


# ---------------------------------------------------------------------------
# Progress, stored like rustlings: header, current exercise, then done exercises
# ---------------------------------------------------------------------------
@dataclass
class State:
    current: str | None = None
    done: set[str] = field(default_factory=set)

    @classmethod
    def load(cls, path: Path | None = None) -> Self:
        path = path or STATE_FILE
        if not path.exists():
            return cls()
        lines = [l.strip() for l in path.read_text(encoding="utf-8").splitlines()[1:]]   # skip the header
        if lines and not lines[0]:
            # the layout save() writes: blank, current (empty when there is none), blank, done exercises
            return cls(lines[1] if len(lines) > 1 and lines[1] else None, {l for l in lines[2:] if l})
        names = [l for l in lines if l]   # blank lines removed by hand: first name is the current one
        return cls(names[0] if names else None, set(names[1:]))

    def save(self, exercises: Sequence[Exercise], path: Path | None = None) -> None:
        path = path or STATE_FILE
        order = [e.name for e in exercises]
        done = sorted(self.done, key=lambda n: order.index(n) if n in order else len(order))
        path.write_text("DON'T EDIT THIS FILE!\n\n" + (self.current or "") + "\n\n" + "\n".join(done) + "\n",
                        encoding="utf-8")

    def current_exercise(self, exercises: Sequence[Exercise]) -> Exercise | None:
        for ex in exercises:
            if ex.name == self.current:
                return ex
        return self.next_pending(exercises)

    def next_pending(self, exercises: Sequence[Exercise], after: str | None = None) -> Exercise | None:
        """First exercise not done, searching from just after `after` and wrapping around."""
        names = [e.name for e in exercises]
        start = names.index(after) + 1 if after in names else 0
        for ex in [*exercises[start:], *exercises[:start]]:
            if ex.name not in self.done:
                return ex
        return None


# ---------------------------------------------------------------------------
# Running tests
# ---------------------------------------------------------------------------
def _pytest(*args: str, capture: bool = True) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--no-header", *args]
    return subprocess.run(cmd, cwd=WORKSPACE, capture_output=capture, text=True, encoding="utf-8", errors="replace")


def run_file(path: StrPath) -> tuple[bool, str]:
    """Run the tests inside one exercise file. Returns (passed, output)."""
    proc = _pytest(str(path), "-x", "-q", "--tb=short")
    # Exit code 5 means no tests were collected, which counts as a failure.
    return proc.returncode == 0, proc.stdout + proc.stderr


def explain(output: str) -> str:
    """A plain-English tip for errors that stop the tests from even running."""
    if "IndentationError" in output or "TabError" in output:
        return ("Tip: Python could not read the file because of its indentation. Every line inside a\n"
                "function must start at the same column as its docstring (4 spaces in these files),\n"
                "and you should use spaces, not tabs.")
    if "SyntaxError" in output:
        return "Tip: Python could not read the file. Look at the line shown above for a typo."
    return ""


def junit_results(paths: Iterable[StrPath]) -> dict[str, list[tuple[bool, str]]]:
    """Run pytest on `paths`; return {module name: list of (passed, failure message)}."""
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "report.xml"
        _pytest(*map(str, paths), "-q", f"--junitxml={report}")
        tree = ET.parse(report)
    results: dict[str, list[tuple[bool, str]]] = {}
    for case in tree.iter("testcase"):
        module = case.get("classname", "").rsplit(".", 1)[-1]
        problems = [c for c in case if c.tag in ("failure", "error", "skipped")]
        message = " ".join((c.get("message") or "") for c in problems)
        results.setdefault(module, []).append((not problems, message))
    return results


def check_all(exercises: Sequence[Exercise]) -> set[str]:
    """Run every exercise once. Returns the names of exercises whose tests all pass."""
    results = junit_results([EXERCISES_DIR])
    return {e.name for e in exercises if e.name in results and all(ok for ok, _ in results[e.name])}


def verify(exercises: Sequence[Exercise]) -> list[str]:
    """Maintainers: every hidden solution passes, every pristine stub fails only with NotImplementedError."""
    problems = []
    work = WORKSPACE / ".llmlings-verify"
    shutil.rmtree(work, ignore_errors=True)
    try:
        extract_all_solutions(work / "solutions")
        shutil.copytree(TEMPLATES / "exercises", work / "exercises")
        solved = junit_results([work / "solutions"])
        stubs = junit_results([work / "exercises"])
    finally:
        shutil.rmtree(work, ignore_errors=True)
    for ex in exercises:
        if not solved.get(ex.name):
            problems.append(f"{ex.rel_path}: solution has no tests")
        elif not all(ok for ok, _ in solved[ex.name]):
            problems.append(f"{ex.rel_path}: solution fails its tests")
        if any(ok or "NotImplementedError" not in msg for ok, msg in stubs.get(ex.name, [])):
            problems.append(f"{ex.rel_path}: stub passes a test or fails for another reason")
    return problems
