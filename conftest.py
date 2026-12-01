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

# exercises/ and solutions/ are not tracked by git: create anything missing on a fresh clone.
from llmlings.core import ensure_workspace  # noqa: E402

ensure_workspace()


@pytest.fixture(scope="session")
def verdict_text():
    return (DATA_DIR / "the-verdict.txt").read_text(encoding="utf-8")
