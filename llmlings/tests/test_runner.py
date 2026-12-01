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
    leaked = [p.name for p in (core.ROOT / "solutions").glob("ex*.py")] if (core.ROOT / "solutions").exists() else []
    state = core.State.load()
    assert set(p.removesuffix(".py") for p in leaked) <= state.unlocked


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
