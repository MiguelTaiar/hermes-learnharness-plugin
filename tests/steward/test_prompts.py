"""Tests for steward.prompts source_digest and prompt builders."""

from __future__ import annotations

import json

from steward.models import CandidateMatch
from steward.prompts import build_auditor_user_text, build_extractor_user_text, source_digest
from store.models import (
    DerivedGraph,
    ExtractedProposition,
    GraphChain,
    GraphNode,
    ProvenancePoint,
    SessionFindings,
)


def test_source_digest_scopes_strictly_to_chat_id() -> None:
    graph = DerivedGraph(
        nodes=(
            GraphNode(
                "n_1",
                "Keys",
                "Tokens emit keys.",
                (),
                "2026-11-22T00:00:00Z",
                (ProvenancePoint("chat_1", "m1"),),
            ),
            GraphNode(
                "n_2",
                "Queries",
                "Tokens emit queries.",
                (),
                "2026-11-22T00:00:00Z",
                (ProvenancePoint("chat_1", "m1"),),
            ),
            GraphNode(
                "n_other",
                "Other",
                "From another chat.",
                (),
                "2026-11-22T00:00:00Z",
                (ProvenancePoint("chat_2", "m1"),),
            ),
        ),
        chains=(
            GraphChain(
                "arg_1", ("n_1",), "n_2", "2026-11-22T00:00:00Z", (ProvenancePoint("chat_1", ""),)
            ),
            GraphChain(
                "arg_2",
                ("n_other",),
                "n_2",
                "2026-11-22T00:00:00Z",
                (ProvenancePoint("chat_2", ""),),
            ),
        ),
    )

    assert source_digest(graph, "chat_empty") == ""
    digest = source_digest(graph, "chat_1")
    assert "THE GRAPH SO FAR" in digest
    assert "n_1 | Keys | Tokens emit keys." in digest
    assert "n_other" not in digest
    assert "[n_1 ⇒ n_2]" in digest
    assert "arg_2" not in digest

    extractor_text = build_extractor_user_text(
        ["TEACHER [m2] Next idea."], title="Attention", digest=digest
    )
    assert extractor_text.startswith("# Attention")
    assert "THE GRAPH SO FAR" in extractor_text
    assert "TEACHER [m2] Next idea." in extractor_text


def test_build_auditor_user_text_deduplicates_candidates() -> None:
    findings = SessionFindings(
        propositions=(
            ExtractedProposition("p1", "Idea 1", "Stmt 1", message_id="m1"),
            ExtractedProposition("p2", "Idea 2", "Stmt 2", message_id="m1"),
        ),
        chains=(),
    )
    shared = CandidateMatch("n_shared", 5.0, "Shared", "Shared stmt", ("alias",))
    auditor_json = json.loads(build_auditor_user_text(findings, {"p1": [shared], "p2": [shared]}))
    assert len(auditor_json["candidates"]) == 1
    assert auditor_json["matches"] == {"p1": ["n_shared"], "p2": ["n_shared"]}
