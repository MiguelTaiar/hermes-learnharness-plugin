"""Domain error hierarchy for content ingestion."""

from __future__ import annotations


class IngestionError(Exception):
    """Base exception for all content-ingestion failures."""


class UnsafeUrlError(IngestionError):
    """Raised when a URL fails SSRF or scheme safety validation."""


class FetchError(IngestionError):
    """Raised when remote content cannot be retrieved."""


class TranscriptUnavailableError(IngestionError):
    """Raised when a YouTube transcript is disabled or unavailable."""
