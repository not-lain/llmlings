"""Tests for the llmlings runner. Run with: uv run pytest llmlings/tests"""

import zipfile

import pytest

from llmlings import core


@pytest.fixture(scope="module")
def exercises():
    return core.load_exercises()


def test_info_toml_matches_templates_and_vault(exercises):
    from_info = [e.rel_path for e in exercises]
    assert len(from_info) == len(set(from_info))
    assert len({e.name for e in exercises}) == len(exercises), "names must be unique"
    templates = {p.relative_to(core.TEMPLATES / "exercises").as_posix()
                 for p in (core.TEMPLATES / "exercises").rglob("*.py")}
    assert set(from_info) == templates
    with zipfile.ZipFile(core.SOLUTIONS_ZIP) as zf:
        assert set(zf.namelist()) == templates


def test_every_exercise_has_a_title_and_hint(exercises):
    for e in exercises:
        assert e.title and e.title != e.name, e.name
        assert len(e.hint) > 40, e.name
        assert "—" not in e.hint, e.name


def test_every_topic_has_a_readme(exercises):
    for d in {e.dir for e in exercises}:
        assert (core.TEMPLATES / "exercises" / d / "README.md").exists(), d
    assert (core.TEMPLATES / "solutions" / "README.md").exists()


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


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "EXERCISES_DIR", tmp_path / "exercises")
    monkeypatch.setattr(core, "SOLUTIONS_DIR", tmp_path / "solutions")
    return tmp_path


def test_ensure_workspace_creates_missing_files_only(workspace, exercises):
    first = exercises[0]
    first.path.parent.mkdir(parents=True)
    first.path.write_text("my work", encoding="utf-8")

    created = core.ensure_workspace(exercises)
    assert f"exercises/{first.rel_path}" not in created
    assert first.path.read_text(encoding="utf-8") == "my work"
    assert all(e.path.exists() for e in exercises)
    assert all(e.solution_path.read_text(encoding="utf-8") == core.PLACEHOLDER for e in exercises)
    assert (workspace / "solutions" / "README.md").exists()
    assert core.ensure_workspace(exercises) == []


def test_unlock_and_reset(workspace, exercises):
    core.ensure_workspace(exercises)
    ex = core.find_exercise(exercises, "attention3")
    core.unlock_solution(ex)
    solved = ex.solution_path.read_text(encoding="utf-8")
    assert "class CausalAttention" in solved and "raise NotImplementedError(" not in solved
    others = [e for e in exercises if e != ex]
    assert all(e.solution_path.read_text(encoding="utf-8") == core.PLACEHOLDER for e in others)

    ex.path.write_text("broken", encoding="utf-8")
    core.reset_exercise(ex)
    assert ex.path.read_bytes() == ex.pristine.read_bytes()


def test_run_file_on_a_solution_passes(workspace, exercises):
    ex = core.find_exercise(exercises, "embeddings1")
    core.ensure_workspace(exercises)
    core.unlock_solution(ex)
    passed, output = core.run_file(ex.solution_path)
    assert passed, output
    passed, output = core.run_file(ex.path)
    assert not passed and "NotImplementedError" in output


def test_verify_whole_course(exercises):
    assert core.verify(exercises) == []
