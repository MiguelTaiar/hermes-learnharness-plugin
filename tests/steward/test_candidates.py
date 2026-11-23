"""Tests for steward.candidates lexical/BM25-style ranking and short-circuiting."""

from __future__ import annotations

from steward.candidates import has_any_candidates, prepare_auditor_candidates
from store.models import ExtractedProposition, GraphNode, ProvenancePoint


def test_prepare_auditor_candidates_ranks_exact_and_bm25_matches_and_short_circuits_zero_overlap() -> (
    None
):
    nodes = [
        GraphNode(
            id="n_dot",
            name="Dot Product Similarity",
            statement="The dot product measures alignment between two vectors.",
            aliases=("inner product alignment",),
            created_at="2026-11-22T00:00:00Z",
            provenance=(ProvenancePoint("chat_1", "m1"),),
        ),
        GraphNode(
            id="n_softmax",
            name="Softmax Normalization",
            statement="Exponentiates logits and divides by their sum.",
            aliases=("normalized exponential",),
            created_at="2026-11-22T00:00:00Z",
            provenance=(ProvenancePoint("chat_1", "m2"),),
        ),
        GraphNode(
            id="n_kv",
            name="KV Cache",
            statement="Caches past key and value projections during decoding.",
            aliases=(),
            created_at="2026-11-22T00:00:00Z",
            provenance=(ProvenancePoint("chat_1", "m3"),),
        ),
    ]

    findings = [
        ExtractedProposition(
            id="p1",
            name="Inner Product Alignment",
            statement="Alignment between query and key vectors is computed by inner product.",
            aliases=("dot product similarity",),
            message_id="m4",
        ),
        ExtractedProposition(
            id="p2",
            name="Photosynthesis",
            statement="Chloroplasts convert sunlight into chemical energy.",
            message_id="m5",
        ),
    ]

    cand_map = prepare_auditor_candidates(nodes, findings, top_k=2)
    assert len(cand_map["p1"]) >= 1
    assert cand_map["p1"][0].node_id == "n_dot"
    assert len(cand_map["p1"]) <= 2
    assert cand_map["p2"] == []
    assert has_any_candidates(cand_map) is True

    empty_map = prepare_auditor_candidates(nodes, [findings[1]], top_k=5)
    assert empty_map == {"p2": []}
    assert has_any_candidates(empty_map) is False
