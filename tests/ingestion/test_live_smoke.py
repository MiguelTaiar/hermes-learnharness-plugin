"""Opt-in live network smoke tests (skipped unless LEARNHARNESS_LIVE_TESTS=1)."""

from __future__ import annotations

import os

import pytest

from ingestion import ingest

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        os.environ.get("LEARNHARNESS_LIVE_TESTS") != "1",
        reason="Set LEARNHARNESS_LIVE_TESTS=1 to run live network smoke tests.",
    ),
]


def test_live_public_webpage_smoke() -> None:
    src = ingest("https://example.com")
    assert src.status == "ok"
    assert src.title
    assert 0 < len(src.excerpt) <= 8_000
