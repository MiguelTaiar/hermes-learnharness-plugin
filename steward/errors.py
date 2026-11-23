"""Domain error hierarchy for the LearnHarness graph steward."""

from __future__ import annotations


class StewardError(Exception):
    """Base exception for all graph-steward failures."""


class ExtractionValidationError(StewardError):
    """Raised when structured LLM output fails anchor, chain, or link validation."""


class LlmStructuredError(StewardError):
    """Raised when the underlying structured LLM call fails or returns invalid data."""
