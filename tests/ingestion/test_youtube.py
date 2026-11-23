"""Offline unit tests for YouTube transcript selection and oEmbed title fetching."""

from __future__ import annotations

from dataclasses import dataclass

import httpx
from youtube_transcript_api import IpBlocked, TranscriptsDisabled

from ingestion.models import IngestionConfig
from ingestion.youtube import (
    fetch_oembed_title,
    fetch_youtube,
    format_transcript_snippets,
    select_transcript,
)


@dataclass
class _FakeSnippet:
    text: str
    start: float = 0.0
    duration: float = 1.0


class _FakeTranscript:
    def __init__(
        self, language_code: str, is_generated: bool, snippets: list[_FakeSnippet]
    ) -> None:
        self.language_code = language_code
        self.is_generated = is_generated
        self._snippets = snippets

    def fetch(self) -> list[_FakeSnippet]:
        return self._snippets


class _FakeTranscriptApi:
    def __init__(self, items: list[_FakeTranscript] | Exception) -> None:
        self._items = items

    def list(self, _video_id: str) -> list[_FakeTranscript]:
        if isinstance(self._items, Exception):
            raise self._items
        return self._items


def test_select_transcript_follows_four_tier_cascade() -> None:
    auto_en = _FakeTranscript("en", True, [])
    auto_pt = _FakeTranscript("pt", True, [])
    manual_es = _FakeTranscript("es", False, [])
    manual_en = _FakeTranscript("en-US", False, [])

    assert select_transcript([auto_en, manual_es, manual_en], ("en",)) is manual_en
    assert select_transcript([auto_en, manual_es], ("en",)) is manual_es
    assert select_transcript([auto_pt, auto_en], ("en",)) is auto_en
    assert select_transcript([auto_pt], ("en",)) is auto_pt
    assert select_transcript([], ("en",)) is None


def test_format_transcript_snippets_strips_noise_and_joins_paragraphs() -> None:
    snippets = [
        _FakeSnippet("[Music] Welcome to   attention."),
        _FakeSnippet("Queries match keys. [Applause]"),
    ]
    assert format_transcript_snippets(snippets) == "Welcome to attention. Queries match keys."


def test_fetch_oembed_title_success_and_fallback() -> None:
    ok_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(200, json={"title": "Attention   Explained"})
        )
    )
    assert fetch_oembed_title("dQw4w9WgXcQ", http_client=ok_client) == "Attention Explained"

    err_client = httpx.Client(transport=httpx.MockTransport(lambda _req: httpx.Response(404)))
    assert (
        fetch_oembed_title("dQw4w9WgXcQ", http_client=err_client) == "YouTube video (dQw4w9WgXcQ)"
    )


def test_fetch_youtube_success_and_partial_fallbacks() -> None:
    oembed_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(200, json={"title": "Transformers 101"})
        )
    )
    api = _FakeTranscriptApi(
        [_FakeTranscript("en", False, [_FakeSnippet("Self-attention computes weighted sums.")])]
    )
    src = fetch_youtube(
        "dQw4w9WgXcQ",
        canonical_url="https://youtu.be/dQw4w9WgXcQ",
        user_focus="focus on softmax",
        config=IngestionConfig(max_inline_chars=500),
        transcript_api=api,
        http_client=oembed_client,
        redact_fn=lambda s: s.replace("weighted", "[REDACTED]"),
    )
    assert src.status == "ok"
    assert src.title == "Transformers 101"
    assert src.user_focus == "focus on softmax"
    assert "[REDACTED]" in src.full_text
    assert src.language == "en"

    for exc in (TranscriptsDisabled("dQw4w9WgXcQ"), IpBlocked("dQw4w9WgXcQ")):
        partial = fetch_youtube(
            "dQw4w9WgXcQ",
            canonical_url="https://youtu.be/dQw4w9WgXcQ",
            transcript_api=_FakeTranscriptApi(exc),
            http_client=oembed_client,
        )
        assert partial.status == "partial"
        assert partial.title == "Transformers 101"
        assert partial.full_text == ""
        assert partial.warning
