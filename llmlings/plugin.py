"""pytest plugin loaded by every workspace's conftest.py: fixtures the exercises share."""

from pathlib import Path

import pytest

DATA_DIR = Path(__file__).resolve().parent / "data"


@pytest.fixture(scope="session")
def verdict_text() -> str:
    """The short story "The Verdict" that the book trains on."""
    return (DATA_DIR / "the-verdict.txt").read_text(encoding="utf-8")
