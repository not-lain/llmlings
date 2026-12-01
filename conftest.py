import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

# The book's reference code comes from the llms-from-scratch package (see pyproject.toml).
sys.path.insert(0, str(ROOT))

# exercises/ and solutions/ are not tracked by git: create anything missing on a fresh clone.
from llmlings.core import ensure_workspace  # noqa: E402

ensure_workspace()


@pytest.fixture(scope="session")
def verdict_text():
    return (DATA_DIR / "the-verdict.txt").read_text(encoding="utf-8")
