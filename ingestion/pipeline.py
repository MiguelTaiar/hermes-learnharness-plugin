"""Top-level content ingestion orchestrator."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Any

import httpx

from .classify import classify_input
from .errors import UnsafeUrlError
from .models import IngestedSource, IngestionConfig
from .web import fetch_web
from .youtube import fetch_youtube


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def ingest(
    raw_input: str,
    *,
    config: IngestionConfig | None = None,
    dispatch_tool: Callable[[str, dict[str, Any]], str] | None = None,
    redact_fn: Callable[[str], str] | None = None,
    transcript_api: Any | None = None,
    http_client: httpx.Client | None = None,
    resolver: Callable[[str], Sequence[str]] | None = None,
    now_iso: str | None = None,
) -> IngestedSource:
    """Classify and ingest a topic, YouTube URL, or web article into a bounded IngestedSource."""
    cfg = config or IngestionConfig()
    fetched_at = now_iso or _utc_now_iso()
    classified = classify_input(raw_input)

    if classified.kind == "topic":
        topic = classified.raw_input.strip()
        if redact_fn is not None:
            topic = redact_fn(topic)
        return IngestedSource(
            kind="topic",
            ref=topic,
            title=topic or "Learning Session",
            user_focus="",
            full_text="",
            excerpt="",
            truncated=False,
            char_count=0,
            language=None,
            fetched_at=fetched_at,
            status="ok",
            warning=None,
        )

    if classified.kind == "youtube" and classified.video_id is not None:
        return fetch_youtube(
            classified.video_id,
            canonical_url=classified.url
            or f"https://www.youtube.com/watch?v={classified.video_id}",
            user_focus=classified.user_focus,
            config=cfg,
            transcript_api=transcript_api,
            http_client=http_client,
            redact_fn=redact_fn,
            now_iso=fetched_at,
        )

    assert classified.url is not None
    try:
        return fetch_web(
            classified.url,
            user_focus=classified.user_focus,
            config=cfg,
            dispatch_tool=dispatch_tool,
            http_client=http_client,
            resolver=resolver,
            redact_fn=redact_fn,
            now_iso=fetched_at,
        )
    except UnsafeUrlError:
        raise
    except Exception as exc:
        return IngestedSource(
            kind="url",
            ref=classified.url,
            title=classified.url,
            user_focus=classified.user_focus,
            full_text="",
            excerpt="",
            truncated=False,
            char_count=0,
            language=None,
            fetched_at=fetched_at,
            status="error",
            warning=f"Ingestion failed: {exc}",
        )
