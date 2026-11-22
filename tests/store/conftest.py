"""Shared fixtures for session-store tests."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    """Return an isolated temporary LearnHarness data directory."""
    root = tmp_path / "learnharness-data"
    root.mkdir(parents=True, exist_ok=True)
    return root
