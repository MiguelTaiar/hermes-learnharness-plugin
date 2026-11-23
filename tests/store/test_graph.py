"""Tests for store.graph merger, simplify_chains, and query readers."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager

import pytest

from store.graph import (
    find_propositions,
    get_graph,
    list_propositions,
    list_sessions,
    merge_findings,
    simplify_chains,
)
from store.models import (
    AuditLink,
    AuditVerdicts,
    ChatRecord,
    CoverageEntry,
    ExtractedChain,
    ExtractedProposition,
    GraphChain,
    GraphNode,
    ProvenancePoint,
    SessionCheckpoint,
    SessionFindings,
)


class _FakeGraphLedger:
    def __init__(self, *, fail_on_chain: bool = False) -> None:
        self.nodes: list[GraphNode] = []
        self.chains: list[GraphChain] = []
        self.coverage: list[CoverageEntry] = []
        self.checkpoints: list[SessionCheckpoint] = []
        self.stamped = False
        self.fail_on_chain = fail_on_chain

    @contextmanager
    def lock(self) -> Iterator[None]:
        yield

    def ensure_format_stamp(self) -> None:
        self.stamped = True

    def read_nodes(self) -> list[GraphNode]:
        return list(self.nodes)

    def read_chains(self) -> list[GraphChain]:
        return list(self.chains)

    def append_node(self, node: GraphNode) -> None:
        self.nodes.append(node)

    def append_chain(self, chain: GraphChain) -> None:
        if self.fail_on_chain:
            raise RuntimeError("simulated disk error")
        self.chains.append(chain)

    def rewrite_chains(self, chains: Sequence[GraphChain]) -> None:
        self.chains = list(chains)

    def append_coverage(self, entry: CoverageEntry) -> None:
        self.coverage.append(entry)

    def append_checkpoint(self, checkpoint: SessionCheckpoint) -> None:
        self.checkpoints.append(checkpoint)


class _FakeSessionMeta:
    def __init__(self, records: list[ChatRecord]) -> None:
        self._records = records

    def list_chat_records(self) -> list[ChatRecord]:
        return list(self._records)


def test_get_graph_first_line_wins_and_unions_provenance() -> None:
    ledger = _FakeGraphLedger()
    ledger.nodes.extend(
        [
            GraphNode(
                id="n_aaaaaaaaaaaa",
                name="Quadratic Attention",
                statement="Self-attention scales O(n^2) with sequence length.",
                aliases=("O(n^2) attention",),
                created_at="2026-11-22T10:00:00Z",
                provenance=(ProvenancePoint("chat_1", "msg_1"),),
            ),
            GraphNode(
                id="n_aaaaaaaaaaaa",
                name="Ignored Later Name",
                statement="Attention cost grows quadratically in tokens.",
                aliases=("O(n^2) attention", "quadratic scaling"),
                created_at="2026-11-22T11:00:00Z",
                provenance=(
                    ProvenancePoint("chat_1", "msg_1"),
                    ProvenancePoint("chat_2", "msg_9"),
                ),
            ),
        ]
    )
    ledger.chains.extend(
        [
            GraphChain(
                id="arg_111111111111",
                premises=("n_b", "n_a"),
                conclusion="n_c",
                created_at="2026-11-22T10:00:00Z",
                provenance=(ProvenancePoint("chat_1", ""),),
            ),
            GraphChain(
                id="arg_222222222222",
                premises=("n_a", "n_b"),
                conclusion="n_c",
                created_at="2026-11-22T12:00:00Z",
                provenance=(ProvenancePoint("chat_2", ""),),
            ),
        ]
    )

    graph = get_graph(ledger)
    assert len(graph.nodes) == 1
    node = graph.nodes[0]
    assert node.name == "Quadratic Attention"
    assert node.statement == "Self-attention scales O(n^2) with sequence length."
    assert node.aliases == (
        "O(n^2) attention",
        "Attention cost grows quadratically in tokens.",
        "quadratic scaling",
    )
    assert node.provenance == (
        ProvenancePoint("chat_1", "msg_1"),
        ProvenancePoint("chat_2", "msg_9"),
    )

    assert len(graph.chains) == 1
    assert graph.chains[0].id == "arg_111111111111"
    assert graph.chains[0].premises == ("n_b", "n_a")
    assert len(graph.chains[0].provenance) == 2


def test_simplify_chains_applies_subset_and_transitive_ancestry_rules() -> None:
    # [A, B] => X, [X, C] => Y makes [A, B, C] => Y redundant (ancestry-cover).
    # [A, D] => Y is an independent derivation and must remain.
    c1 = GraphChain(
        "arg_1", ("n_a", "n_b"), "n_x", "2026-11-22T01:00:00Z", (ProvenancePoint("chat_1"),)
    )
    c2 = GraphChain(
        "arg_2", ("n_x", "n_c"), "n_y", "2026-11-22T02:00:00Z", (ProvenancePoint("chat_1"),)
    )
    c3 = GraphChain(
        "arg_3", ("n_a", "n_b", "n_c"), "n_y", "2026-11-22T03:00:00Z", (ProvenancePoint("chat_1"),)
    )
    c4 = GraphChain(
        "arg_4", ("n_x", "n_c", "n_z"), "n_y", "2026-11-22T04:00:00Z", (ProvenancePoint("chat_1"),)
    )
    c5 = GraphChain(
        "arg_5", ("n_a", "n_d"), "n_y", "2026-11-22T05:00:00Z", (ProvenancePoint("chat_1"),)
    )

    kept = simplify_chains([c1, c2, c3, c4, c5])
    assert [c.id for c in kept] == ["arg_1", "arg_2", "arg_5"]


def test_merge_findings_links_resolves_digest_endpoints_and_checkpoints_last() -> None:
    ledger = _FakeGraphLedger()
    cov1 = CoverageEntry("chat_1", "m1", "fp1", 10, "2026-11-22T10:00:00Z")
    stats1 = merge_findings(
        "chat_1",
        SessionFindings(
            propositions=(
                ExtractedProposition(
                    "p1", "Keys", "Each token emits a key vector.", message_id="m1"
                ),
                ExtractedProposition(
                    "p2", "Queries", "Each token emits a query vector.", message_id="m1"
                ),
            ),
            chains=(
                ExtractedChain(("p2",), "p2"),  # pure self-loop -> empty premises -> skipped
                ExtractedChain(("p1", "p2"), "p2"),  # self-premise dropped -> ("p1",) => "p2"
            ),
        ),
        AuditVerdicts(links=()),
        ledger,
        folded_at="2026-11-22T10:00:00Z",
        coverage=[cov1],
        now_iso="2026-11-22T10:00:00Z",
    )
    assert stats1.nodes == 2
    assert stats1.chains == 1
    assert len(ledger.chains) == 1
    assert ledger.chains[0].premises == (ledger.nodes[0].id,)
    assert len(ledger.coverage) == 1

    existing_keys_id = ledger.nodes[0].id
    existing_queries_id = ledger.nodes[1].id

    # Second batch links p1 -> existing_keys_id, falls back on unknown linkTo, and mixes digest ID + local ID in chain.
    cov2 = CoverageEntry("chat_2", "m2", "fp2", 12, "2026-11-22T11:00:00Z")
    stats2 = merge_findings(
        "chat_2",
        SessionFindings(
            propositions=(
                ExtractedProposition(
                    "p1", "Key Vector", "Tokens have key vectors.", message_id="m2"
                ),
                ExtractedProposition(
                    "p3",
                    "Attention Score",
                    "Dot product of query and key gives score.",
                    message_id="m2",
                ),
            ),
            chains=(
                ExtractedChain((existing_queries_id, "p1"), "p3"),
                ExtractedChain(("missing_id",), "p3"),  # dropped cleanly
            ),
        ),
        AuditVerdicts(
            links=(
                AuditLink("p1", existing_keys_id),
                AuditLink("p3", "n_does_not_exist"),
            )
        ),
        ledger,
        folded_at="2026-11-22T11:00:00Z",
        coverage=[cov2],
        now_iso="2026-11-22T11:00:00Z",
    )
    assert stats2.nodes == 1
    assert stats2.chains == 1
    assert len(ledger.coverage) == 2

    # Coverage must NOT be appended if chain write fails
    failing_ledger = _FakeGraphLedger(fail_on_chain=True)
    with pytest.raises(RuntimeError, match="simulated disk error"):
        merge_findings(
            "chat_3",
            SessionFindings(
                propositions=(
                    ExtractedProposition("a", "A", "Stmt A", message_id="m1"),
                    ExtractedProposition("b", "B", "Stmt B", message_id="m1"),
                ),
                chains=(ExtractedChain(("a",), "b"),),
            ),
            AuditVerdicts(links=()),
            failing_ledger,
            folded_at="2026-11-22T12:00:00Z",
            coverage=[cov1],
        )
    assert failing_ledger.coverage == []


def test_query_helpers_list_sessions_propositions_and_find() -> None:
    ledger = _FakeGraphLedger()
    ledger.nodes.extend(
        [
            GraphNode(
                "n_1",
                "Softmax Normalization",
                "Turns logits into probabilities.",
                ("softmax",),
                "2026-11-22T10:00:00Z",
                (ProvenancePoint("chat_a", "m1"),),
            ),
            GraphNode(
                "n_2",
                "KV Cache",
                "Stores past keys and values for decoding.",
                ("key-value cache",),
                "2026-11-22T11:00:00Z",
                (ProvenancePoint("chat_b", "m2"),),
            ),
        ]
    )
    meta = _FakeSessionMeta(
        [
            ChatRecord(
                "chat_a", "Attention Basics", "2026-11-22T09:00:00Z", "2026-11-22T10:00:00Z", ()
            ),
            ChatRecord(
                "chat_b", "Inference Speed", "2026-11-22T10:30:00Z", "2026-11-22T12:00:00Z", ()
            ),
        ]
    )

    sessions = list_sessions(ledger, meta)
    assert [s.id for s in sessions] == ["chat_b", "chat_a"]
    assert sessions[0].name == "Inference Speed"

    assert [n.id for n in list_propositions(ledger, chat_id="chat_a")] == ["n_1"]
    assert [n.id for n in find_propositions(ledger, "softmax")] == ["n_1"]
    assert [n.id for n in find_propositions(ledger, "*key*")] == ["n_2"]
