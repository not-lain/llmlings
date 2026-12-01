"""Tests for the llmlings runner. Run with: uv run pytest llmlings/tests"""

import re
import zipfile

import pytest

from llmlings import core


@pytest.fixture(scope="module")
def steps():
    return core.load_steps()


def test_info_toml_matches_test_files(steps):
    from_info = {s.key for s in steps}
    from_tests = set()
    for test_file in (core.ROOT / "tests").glob("test_ex*.py"):
        exercise = test_file.stem.removeprefix("test_")
        for task in re.findall(r"^def test_(task\d+)_", test_file.read_text(encoding="utf-8"), re.M):
            from_tests.add(f"{exercise}:{task}")
    assert from_info == from_tests


def test_every_task_has_title_and_hint(steps):
    for s in steps:
        assert s.title and len(s.hint) > 40, s.key
        assert "—" not in s.hint, s.key


def test_pristine_stubs_and_vault_cover_every_exercise(steps):
    names = set(core.exercise_names(steps))
    assert {p.stem for p in core.PRISTINE_DIR.glob("ex*.py")} == names
    with zipfile.ZipFile(core.SOLUTIONS_ZIP) as zf:
        assert {n.removesuffix(".py") for n in zf.namelist()} == names
    for p in core.PRISTINE_DIR.glob("ex*.py"):
        assert "NotImplementedError" in p.read_text(encoding="utf-8")


def test_solutions_are_not_lying_around():
    folder = core.ROOT / "solutions"
    visible = {p.stem for p in folder.glob("ex*.py")} if folder.exists() else set()
    unlocked_exercises = {k.split(":")[0] for k in core.State.load().unlocked}
    assert visible <= unlocked_exercises


def _top_level_names(src):
    import ast

    return {n for node in ast.parse(src).body for n in core._defined_names(node)}


def test_partial_solution_reveals_only_unlocked_tasks(steps):
    with zipfile.ZipFile(core.SOLUTIONS_ZIP) as zf:
        for exercise in core.exercise_names(steps):
            titles = {s.task: s.title for s in steps if s.exercise == exercise}
            full = _top_level_names(zf.read(f"{exercise}.py").decode())
            owner = core._task_of_definitions(exercise)

            assert _top_level_names(core.partial_solution(exercise, set(titles), titles)) == full
            nothing = _top_level_names(core.partial_solution(exercise, set(), titles))
            assert all(owner.get(n, 0) == 0 for n in nothing), (exercise, nothing)
            first = _top_level_names(core.partial_solution(exercise, {1}, titles))
            assert {n for n in first if owner.get(n) not in (None, 0)} <= {n for n, t in owner.items() if t == 1}


def test_unlock_tasks_writes_solution_file(tmp_path, monkeypatch, steps):
    monkeypatch.setattr(core, "UNLOCKED_DIR", tmp_path)
    state = core.State()
    key = "ex05_attention:task1"
    assert core.unlock_tasks(state, steps, [key]) == {key}
    text = (tmp_path / "ex05_attention.py").read_text(encoding="utf-8")
    assert "def simple_attention" in text and "class MultiHeadAttention" not in text
    assert "Locked. Pass task 4" in text
    assert core.unlock_tasks(state, steps, [key]) == set()


def test_state_round_trip_and_next_pending(tmp_path, steps):
    path = tmp_path / "state.json"
    state = core.State(current=steps[1].key, done={steps[0].key, steps[2].key})
    state.save(path)
    loaded = core.State.load(path)
    assert loaded == state
    assert loaded.current_step(steps) == steps[1]
    assert loaded.next_pending(steps, after=steps[1].key) == steps[3]
    assert loaded.next_pending(steps, after=steps[-1].key) == steps[1]
    assert core.State().current_step(steps) == steps[0]


def test_exercise_complete(steps):
    ex1 = [s for s in steps if s.exercise == steps[0].exercise]
    state = core.State(done={s.key for s in ex1[:-1]})
    assert not state.exercise_complete(steps, steps[0].exercise)
    state.done.add(ex1[-1].key)
    assert state.exercise_complete(steps, steps[0].exercise)


def test_find_exercise(steps):
    assert core.find_exercise(steps, "ex05") == "ex05_attention"
    assert core.find_exercise(steps, "5") == "ex05_attention"
    with pytest.raises(SystemExit):
        core.find_exercise(steps, "ex99")


def test_run_step_passes_in_solutions_mode(monkeypatch, steps):
    monkeypatch.setenv("LLMLINGS_TARGET", "solutions")
    step = next(s for s in steps if s.exercise == "ex04_embeddings" and s.task == 1)
    passed, output = core.run_step(step)
    assert passed, output


def test_check_all_in_solutions_mode_passes_everything(monkeypatch, steps):
    monkeypatch.setenv("LLMLINGS_TARGET", "solutions")
    assert core.check_all(steps) == {s.key for s in steps}


def test_legacy_unlocked_exercise_names_upgrade(steps):
    state = core.State(unlocked={"ex01_tokenizer", "ex05_attention:task1"}).upgrade(steps)
    ex01 = {s.key for s in steps if s.exercise == "ex01_tokenizer"}
    assert state.unlocked == ex01 | {"ex05_attention:task1"}


def test_ensure_exercises_creates_missing_stubs_only(tmp_path):
    (tmp_path / "ex01_tokenizer.py").write_text("my work", encoding="utf-8")
    created = core.ensure_exercises(tmp_path)
    assert "ex01_tokenizer.py" not in created
    assert (tmp_path / "ex01_tokenizer.py").read_text(encoding="utf-8") == "my work"
    assert len(created) == len(list(core.PRISTINE_DIR.glob("ex*.py"))) - 1
    assert (tmp_path / "__init__.py").exists()
    assert core.ensure_exercises(tmp_path) == []
