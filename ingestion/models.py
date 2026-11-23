"""Data models and text-bounding helpers for content ingestion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

InputKind = Literal["topic", "youtube", "url"]


@dataclass(frozen=True, slots=True)
class ClassifiedInput:
    kind: InputKind
    raw_input: str
    url: str | None
    video_id: str | None
    user_focus: str


@dataclass(frozen=True, slots=True)
class IngestionConfig:
    timeout_seconds: float = 15.0
    max_download_bytes: int = 2_000_000
    max_full_chars: int = 200_000
    max_inline_chars: int = 8_000
    preferred_languages: tuple[str, ...] = ("en",)
    max_redirects: int = 5


@dataclass(frozen=True, slots=True)
class IngestedSource:
    kind: InputKind
    ref: str
    title: str
    user_focus: str
    full_text: str
    excerpt: str
    truncated: bool
    char_count: int
    language: str | None
    fetched_at: str
    status: Literal["ok", "partial", "error"]
    warning: str | None = None


def bound_text(text: str, max_chars: int) -> tuple[str, bool]:
    """Return (bounded_text, was_truncated) preserving head (70%) and tail (30%)."""
    if max_chars <= 0:
        return "", bool(text)
    if len(text) <= max_chars:
        return text, False
    marker = f"\n\n[... middle truncated — {len(text):,} chars total ...]\n\n"
    if len(marker) >= max_chars:
        return text[:max_chars], True
    budget = max_chars - len(marker)
    head = int(budget * 0.7)
    tail = budget - head
    tail_part = text[-tail:].lstrip() if tail else ""
    bounded = f"{text[:head].rstrip()}{marker}{tail_part}"
    if len(bounded) > max_chars:
        bounded = bounded[:max_chars]
    return bounded, True
