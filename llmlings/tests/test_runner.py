"""Tests for the llmlings runner. Run with: uv run pytest llmlings/tests"""

import zipfile
from pathlib import Path

import pytest

from llmlings import core

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def exercises():
    return core.load_exercises()


@pytest.fixture
def workspace(tmp_path):
    """A fresh workspace made by `llmlings init`."""
    root = core.init_workspace(tmp_path / "ws")
    yield root
    core.use_workspace(REPO)


def test_info_toml_matches_templates_and_vault(exercises):
    from_info = [e.rel_path for e in exercises]
    assert len(from_info) == len(set(from_info))
    assert len({e.name for e in exercises}) == len(exercises), "names must be unique"
    templates = {p.relative_to(core.TEMPLATES / "exercises").as_posix()
                 for p in (core.TEMPLATES / "exercises").rglob("*.py")}
    assert set(from_info) == templates
    with zipfile.ZipFile(core.SOLUTIONS_ZIP) as zf:
        assert set(zf.namelist()) == templates


def test_every_exercise_has_a_title_hint_and_topic_readme(exercises):
    for e in exercises:
        assert e.title and e.title != e.name, e.name
        assert len(e.hint) > 40 and "—" not in e.hint, e.name
        assert (core.TEMPLATES / "exercises" / e.dir / "README.md").exists(), e.dir
    assert (core.TEMPLATES / "solutions" / "README.md").exists()


def test_repo_root_is_a_workspace_with_the_template_config():
    assert core.find_workspace(REPO) == REPO
    for name in ("pytest.ini", "conftest.py"):
        assert (REPO / name).read_text(encoding="utf-8") == \
            (core.WORKSPACE_TEMPLATE / f"{name}.tmpl").read_text(encoding="utf-8"), name


def test_init_creates_a_complete_workspace(workspace, exercises):
    for name in ("pyproject.toml", "pytest.ini", "conftest.py", ".gitignore", ".python-version", "README.md",
                 ".vscode/settings.json", ".llmlings-state.txt", "solutions/README.md"):
        assert (workspace / name).is_file(), name
    assert all(e.path.read_bytes() == e.pristine.read_bytes() for e in exercises)
    assert all(e.solution_path.read_text(encoding="utf-8") == core.PLACEHOLDER for e in exercises)
    assert core.State.load().current == exercises[0].name
    pyproject = (workspace / "pyproject.toml").read_text(encoding="utf-8")
    assert "{llmlings}" not in pyproject and core.llmlings_requirement() in pyproject


def test_init_refuses_a_non_empty_folder(tmp_path):
    (tmp_path / "taken").mkdir()
    (tmp_path / "taken" / "file.txt").write_text("x")
    with pytest.raises(SystemExit):
        core.init_workspace(tmp_path / "taken")


def test_find_workspace_searches_upward(workspace, tmp_path):
    assert core.find_workspace(workspace / "exercises" / "05_attention") == workspace
    assert core.find_workspace(tmp_path) is None


def test_ensure_workspace_never_overwrites_your_work(workspace, exercises):
    first = exercises[0]
    first.path.write_text("my work", encoding="utf-8")
    first.path.with_name("extra.txt").write_text("notes", encoding="utf-8")
    assert core.ensure_workspace(exercises) == []
    assert first.path.read_text(encoding="utf-8") == "my work"


def test_state_round_trip_and_next_pending(tmp_path, exercises):
    path = tmp_path / "state.txt"
    state = core.State(current=exercises[1].name, done={exercises[0].name, exercises[2].name})
    state.save(exercises, path)
    assert path.read_text(encoding="utf-8").startswith("DON'T EDIT THIS FILE!")
    loaded = core.State.load(path)
    assert loaded == state
    assert loaded.current_exercise(exercises) == exercises[1]
    assert loaded.next_pending(exercises, after=exercises[1].name) == exercises[3]
    assert loaded.next_pending(exercises, after=exercises[-1].name) == exercises[1]
    assert core.State().current_exercise(exercises) == exercises[0]


def test_find_exercise(exercises):
    assert core.find_exercise(exercises, "attention3").rel_path == "05_attention/attention3.py"
    assert core.find_exercise(exercises, "exercises/05_attention/attention3.py").name == "attention3"
    with pytest.raises(SystemExit):
        core.find_exercise(exercises, "nope")


def test_unlock_reset_and_run(workspace, exercises):
    ex = core.find_exercise(exercises, "attention3")
    passed, output = core.run_file(ex.path)
    assert not passed and "NotImplementedError" in output

    core.unlock_solution(ex)
    solved = ex.solution_path.read_text(encoding="utf-8")
    assert "class CausalAttention" in solved and "raise NotImplementedError(" not in solved
    assert all(e.solution_path.read_text(encoding="utf-8") == core.PLACEHOLDER for e in exercises if e != ex)
    passed, output = core.run_file(ex.solution_path)
    assert passed, output

    ex.path.write_text("broken", encoding="utf-8")
    core.reset_exercise(ex)
    assert ex.path.read_bytes() == ex.pristine.read_bytes()


def test_check_all_survives_a_file_that_cannot_be_imported(workspace, exercises):
    solved = core.find_exercise(exercises, "intro1")
    solved.path.write_bytes(core.unlock_solution(solved).read_bytes())
    broken = core.find_exercise(exercises, "attention3")
    broken.path.write_text("def oops(:\n", encoding="utf-8")
    assert core.check_all(exercises) == {"intro1"}


def test_verify_whole_course_in_a_fresh_workspace(workspace, exercises):
    assert core.verify(exercises) == []
