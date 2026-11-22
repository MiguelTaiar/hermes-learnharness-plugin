"""Domain error hierarchy for the LearnHarness session and graph store."""

from __future__ import annotations


class StoreError(Exception):
    """Base exception for all session-store failures."""


class PlanTreeError(StoreError):
    """Raised when a Mermaid plan or PlanTree violates DAG or slug invariants."""


class UnsupportedFormatVersionError(StoreError):
    """Raised when an on-disk chat or graph record uses an unsupported version."""


class PathSafetyError(StoreError):
    """Raised when a path or record ID violates data-directory containment."""


class CorruptDataError(StoreError):
    """Raised when stored JSON or JSONL data is malformed or non-compliant."""
