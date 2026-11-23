"""Public API for LearnHarness content ingestion."""

from __future__ import annotations

from .classify import classify_input, extract_youtube_video_id, strip_url_credentials
from .errors import FetchError, IngestionError, TranscriptUnavailableError, UnsafeUrlError
from .html_clean import CleanedHtml, clean_html
from .models import ClassifiedInput, IngestedSource, IngestionConfig, InputKind, bound_text
from .pipeline import ingest
from .safety import assert_safe_url, create_http_client, is_safe_url

__all__ = [
    "ClassifiedInput",
    "CleanedHtml",
    "FetchError",
    "IngestedSource",
    "IngestionConfig",
    "IngestionError",
    "InputKind",
    "TranscriptUnavailableError",
    "UnsafeUrlError",
    "assert_safe_url",
    "bound_text",
    "classify_input",
    "clean_html",
    "create_http_client",
    "extract_youtube_video_id",
    "ingest",
    "is_safe_url",
    "strip_url_credentials",
]
