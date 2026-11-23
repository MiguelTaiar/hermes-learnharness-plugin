"""Shared fixtures for offline content-ingestion tests."""

from __future__ import annotations

from collections.abc import Callable

import pytest


@pytest.fixture
def public_resolver() -> Callable[[str], list[str]]:
    """Offline DNS resolver returning a public documentation IP (93.184.216.34)."""
    return lambda _host: ["93.184.216.34"]
