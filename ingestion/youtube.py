"""YouTube oEmbed title and transcript fetcher with graceful partial fallback."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, datetime
from typing import Any
from urllib.parse import quote

import httpx
from youtube_transcript_api import YouTubeTranscriptApi

from .models import IngestedSource, IngestionConfig, bound_text
from .safety import create_http_client

_NOISE_TAG_RE = re.compile(
    r"\[(?:music|applause|laughter|cheering|silencio|música)\]", re.IGNORECASE
)


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def fetch_oembed_title(
    video_id: str,
    *,
    http_client: httpx.Client | None = None,
    timeout: float = 5.0,
) -> str:
    """Fetch a YouTube video's title via oEmbed, falling back safely on any error."""
    fallback = f"YouTube video ({video_id})"
    video_url = quote(f"https://www.youtube.com/watch?v={video_id}", safe="")
    endpoint = f"https://www.youtube.com/oembed?url={video_url}&format=json"

    owns_client = http_client is None
    client = http_client or create_http_client(timeout=timeout)
    try:
        response = client.get(endpoint, timeout=timeout)
        if response.status_code != 200:
            return fallback
        payload = response.json()
        if isinstance(payload, dict):
            title = payload.get("title")
            if isinstance(title, str) and title.strip():
                return " ".join(title.split())
    except Exception:
        return fallback
    finally:
        if owns_client:
            client.close()
    return fallback


def _matches_lang(code: str, preferred: str) -> bool:
    code_l = code.strip().lower()
    pref_l = preferred.strip().lower()
    return code_l == pref_l or code_l.startswith(f"{pref_l}-")


def select_transcript(
    transcript_list: Iterable[Any],
    preferred_languages: Sequence[str] = ("en",),
) -> Any | None:
    """Select best transcript: manual preferred > any manual > auto preferred > any auto."""
    transcripts = list(transcript_list)
    if not transcripts:
        return None

    manual = [t for t in transcripts if not getattr(t, "is_generated", False)]
    auto = [t for t in transcripts if getattr(t, "is_generated", False)]

    for pref in preferred_languages:
        for item in manual:
            if _matches_lang(str(getattr(item, "language_code", "")), pref):
                return item
    if manual:
        return manual[0]

    for pref in preferred_languages:
        for item in auto:
            if _matches_lang(str(getattr(item, "language_code", "")), pref):
                return item
    if auto:
        return auto[0]
    return transcripts[0]


def format_transcript_snippets(snippets: Sequence[Any]) -> str:
    """Clean and join transcript snippets into readable paragraphs without timestamps."""
    cleaned_chunks: list[str] = []
    for snippet in snippets:
        raw = getattr(snippet, "text", None)
        if raw is None and isinstance(snippet, dict):
            raw = snippet.get("text")
        if not isinstance(raw, str):
            continue
        text = _NOISE_TAG_RE.sub("", raw)
        text = " ".join(text.split())
        if text:
            cleaned_chunks.append(text)

    if not cleaned_chunks:
        return ""

    paragraphs: list[str] = []
    current: list[str] = []
    current_chars = 0
    for chunk in cleaned_chunks:
        current.append(chunk)
        current_chars += len(chunk) + 1
        if current_chars >= 450 and chunk.endswith((".", "!", "?")):
            paragraphs.append(" ".join(current))
            current = []
            current_chars = 0

    if current:
        paragraphs.append(" ".join(current))
    return "\n\n".join(paragraphs)


def fetch_youtube(
    video_id: str,
    *,
    canonical_url: str,
    user_focus: str = "",
    config: IngestionConfig | None = None,
    transcript_api: Any | None = None,
    http_client: httpx.Client | None = None,
    redact_fn: Callable[[str], str] | None = None,
    now_iso: str | None = None,
) -> IngestedSource:
    """Fetch a YouTube video's title and transcript with graceful partial fallback."""
    cfg = config or IngestionConfig()
    fetched_at = now_iso or _utc_now_iso()
    title = fetch_oembed_title(
        video_id,
        http_client=http_client,
        timeout=min(5.0, cfg.timeout_seconds),
    )

    try:
        api = transcript_api or YouTubeTranscriptApi()
        transcript_list = api.list(video_id)
        chosen = select_transcript(transcript_list, cfg.preferred_languages)
        if chosen is None:
            return IngestedSource(
                kind="youtube",
                ref=canonical_url,
                title=title,
                user_focus=user_focus,
                full_text="",
                excerpt="",
                truncated=False,
                char_count=0,
                language=None,
                fetched_at=fetched_at,
                status="partial",
                warning="No captions or transcripts were available for this video.",
            )
        fetched = chosen.fetch()
        language = getattr(chosen, "language_code", None)
        text = format_transcript_snippets(list(fetched))
    except Exception as exc:
        return IngestedSource(
            kind="youtube",
            ref=canonical_url,
            title=title,
            user_focus=user_focus,
            full_text="",
            excerpt="",
            truncated=False,
            char_count=0,
            language=None,
            fetched_at=fetched_at,
            status="partial",
            warning=f"Transcript unavailable for {title}: {exc}",
        )

    if not text:
        return IngestedSource(
            kind="youtube",
            ref=canonical_url,
            title=title,
            user_focus=user_focus,
            full_text="",
            excerpt="",
            truncated=False,
            char_count=0,
            language=language if isinstance(language, str) else None,
            fetched_at=fetched_at,
            status="partial",
            warning=f"Transcript was empty for {title}.",
        )

    full_text = text[: cfg.max_full_chars]
    if redact_fn is not None:
        full_text = redact_fn(full_text)
    excerpt, truncated = bound_text(full_text, cfg.max_inline_chars)
    if redact_fn is not None:
        excerpt = redact_fn(excerpt)

    return IngestedSource(
        kind="youtube",
        ref=canonical_url,
        title=title,
        user_focus=user_focus,
        full_text=full_text,
        excerpt=excerpt,
        truncated=truncated or len(text) > cfg.max_full_chars,
        char_count=len(full_text),
        language=language if isinstance(language, str) else None,
        fetched_at=fetched_at,
        status="ok",
        warning=None,
    )
