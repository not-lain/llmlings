import importlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
REFERENCE_PKG = ROOT.parent / "LLMs-from-scratch" / "pkg"
DATA_DIR = ROOT / "data"

# The book's reference implementation (llms_from_scratch) is imported straight
# from the cloned repo, so no pip install is needed.
sys.path.insert(0, str(REFERENCE_PKG))
sys.path.insert(0, str(ROOT))

# exercises/ is not tracked by git: create any missing stubs on a fresh clone.
from llmlings.core import ensure_exercises  # noqa: E402

ensure_exercises()


def pytest_addoption(parser):
    parser.addoption(
        "--solutions",
        action="store_true",
        help="Run the tests against the hidden solutions in llmlings/solutions.zip.",
    )


@pytest.fixture(scope="session")
def load(request, tmp_path_factory):
    """Return a function that imports exercises.<name>, or the hidden solution with --solutions."""
    package = "exercises"
    if request.config.getoption("--solutions"):
        # Solutions live zipped in llmlings/solutions.zip so they stay out of sight.
        from llmlings.core import extract_all_solutions

        vault = tmp_path_factory.mktemp("vault")
        extract_all_solutions(vault / "solutions_vault")
        sys.path.insert(0, str(vault))
        package = "solutions_vault"

    def _load(name):
        return importlib.import_module(f"{package}.{name}")

    return _load


@pytest.fixture(scope="session")
def verdict_text():
    return (DATA_DIR / "the-verdict.txt").read_text(encoding="utf-8")
