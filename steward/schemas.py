"""Strict JSON schemas for Extractor and Identity Auditor structured outputs."""

from __future__ import annotations

from typing import Any

SESSION_FINDINGS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["propositions", "chains"],
    "properties": {
        "propositions": {
            "type": "array",
            "description": (
                "Only the NEW core ideas this stretch contributes — ideas the prompt's "
                "THE GRAPH SO FAR already holds are referenced by id in chains, never restated here."
            ),
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["id", "name", "statement", "messageId"],
                "properties": {
                    "id": {
                        "type": "string",
                        "description": 'Local id: "p1", "p2", ... — referenced by chains in this call.',
                    },
                    "name": {
                        "type": "string",
                        "description": (
                            "Very short glossary headword / established discipline term. "
                            "Not a sentence; becomes the node's global label."
                        ),
                    },
                    "statement": {
                        "type": "string",
                        "description": (
                            "One true, self-contained, world-facing core idea at full precision. "
                            "Never about the learner, teacher, or session."
                        ),
                    },
                    "aliases": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Verbatim phrasings the source used for the same proposition, if any.",
                    },
                    "messageId": {
                        "type": "string",
                        "description": (
                            'Copy the exact message id from the "TEACHER [id]" label of the passage '
                            "that most directly states or explains this proposition."
                        ),
                    },
                },
            },
        },
        "chains": {
            "type": "array",
            "description": (
                "Every argument this stretch makes; pass [] when none — never omit the field."
            ),
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["premises", "conclusion"],
                "properties": {
                    "premises": {
                        "type": "array",
                        "minItems": 1,
                        "items": {"type": "string"},
                        "description": (
                            "Premise ids used TOGETHER (local ids like 'p1' or existing 'n_...' ids "
                            "from THE GRAPH SO FAR)."
                        ),
                    },
                    "conclusion": {
                        "type": "string",
                        "description": (
                            "Conclusion id (local id like 'p2' or existing 'n_...' id from THE GRAPH SO FAR)."
                        ),
                    },
                },
            },
        },
    },
}

AUDIT_VERDICTS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["links"],
    "properties": {
        "links": {
            "type": "array",
            "description": (
                "Identity verdicts — which findings propositions ARE existing graph nodes. "
                'Omitted findings become new nodes. Pass [] when none match — never omit "links".'
            ),
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["id", "linkTo"],
                "properties": {
                    "id": {
                        "type": "string",
                        "description": 'The proposition id from the findings ("p1", ...).',
                    },
                    "linkTo": {
                        "type": "string",
                        "description": "The id of the EXISTING graph node (n_...) this proposition IS.",
                    },
                },
            },
        }
    },
}
