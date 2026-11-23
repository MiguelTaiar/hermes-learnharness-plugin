"""Public API for the LearnHarness Graph Steward."""

from __future__ import annotations

from .candidates import has_any_candidates, prepare_auditor_candidates
from .errors import ExtractionValidationError, LlmStructuredError, StewardError
from .hermes_adapter import HermesLlmAdapter, register_with_hermes, spawn_hermes_thread
from .models import (
    CandidateMatch,
    ExtractionOutcome,
    StageUsage,
    StewardConfig,
    StructuredCallResult,
    StructuredLlmClient,
)
from .pipeline import GraphSteward
from .prompts import (
    AUDITOR_INSTRUCTIONS,
    EXTRACTOR_INSTRUCTIONS,
    build_auditor_user_text,
    build_extractor_user_text,
    source_digest,
)
from .schemas import AUDIT_VERDICTS_SCHEMA, SESSION_FINDINGS_SCHEMA
from .validate import (
    parse_audit_payload,
    parse_findings_payload,
    validate_audit_links,
    validate_findings_chains,
    validate_session_anchors,
)

__all__ = [
    "AUDITOR_INSTRUCTIONS",
    "AUDIT_VERDICTS_SCHEMA",
    "CandidateMatch",
    "EXTRACTOR_INSTRUCTIONS",
    "ExtractionOutcome",
    "ExtractionValidationError",
    "GraphSteward",
    "HermesLlmAdapter",
    "LlmStructuredError",
    "SESSION_FINDINGS_SCHEMA",
    "StageUsage",
    "StewardConfig",
    "StewardError",
    "StructuredCallResult",
    "StructuredLlmClient",
    "build_auditor_user_text",
    "build_extractor_user_text",
    "has_any_candidates",
    "parse_audit_payload",
    "parse_findings_payload",
    "prepare_auditor_candidates",
    "register_with_hermes",
    "source_digest",
    "spawn_hermes_thread",
    "validate_audit_links",
    "validate_findings_chains",
    "validate_session_anchors",
]
