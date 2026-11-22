"""Deterministic knowledge graph merger, chain simplifier, and graph readers."""

from __future__ import annotations

import re
import secrets
from collections.abc import Sequence
from contextlib import AbstractContextManager
from datetime import UTC, datetime
from typing import Protocol

from .models import (
    AuditVerdicts,
    ChatRecord,
    CoverageEntry,
    DerivedGraph,
    EmissionStats,
    ExtractedChain,
    GraphChain,
    GraphNode,
    GraphSessionSummary,
    ProvenancePoint,
    SessionCheckpoint,
    SessionFindings,
)


class GraphLedgerPort(Protocol):
    """Abstract port for graph ledger persistence."""

    def lock(self) -> AbstractContextManager[None]: ...

    def ensure_format_stamp(self) -> None: ...

    def read_nodes(self) -> list[GraphNode]: ...

    def read_chains(self) -> list[GraphChain]: ...

    def append_node(self, node: GraphNode) -> None: ...

    def append_chain(self, chain: GraphChain) -> None: ...

    def rewrite_chains(self, chains: Sequence[GraphChain]) -> None: ...

    def append_coverage(self, entry: CoverageEntry) -> None: ...

    def append_checkpoint(self, checkpoint: SessionCheckpoint) -> None: ...


class SessionMetadataPort(Protocol):
    """Abstract port for reading session titles and timestamps."""

    def list_chat_records(self) -> list[ChatRecord]: ...


def new_graph_node_id() -> str:
    return f"n_{secrets.token_hex(6)}"


def new_graph_chain_id() -> str:
    return f"arg_{secrets.token_hex(6)}"


def chain_key(premises: Sequence[str], conclusion: str) -> str:
    """Canonical merge key for a reasoning chain: sorted premises + conclusion."""
    return f"{'+'.join(sorted(premises))}>{conclusion}"


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _union_provenance(
    target: list[ProvenancePoint],
    points: Sequence[ProvenancePoint],
) -> None:
    seen = {(pt.chat_id, pt.message_id) for pt in target}
    for pt in points:
        key = (pt.chat_id, pt.message_id)
        if key not in seen:
            target.append(pt)
            seen.add(key)


def get_graph(ledgers: GraphLedgerPort) -> DerivedGraph:
    """Fold node and chain ledgers into the merged DerivedGraph."""
    node_acc: dict[str, dict[str, object]] = {}
    for line in ledgers.read_nodes():
        existing = node_acc.get(line.id)
        if existing is None:
            node_acc[line.id] = {
                "id": line.id,
                "name": line.name,
                "statement": line.statement,
                "aliases": list(line.aliases),
                "created_at": line.created_at,
                "provenance": list(line.provenance),
            }
            continue
        aliases: list[str] = existing["aliases"]  # type: ignore[assignment]
        for phrasing in (line.statement, *line.aliases):
            if phrasing and phrasing not in aliases:
                aliases.append(phrasing)
        provenance: list[ProvenancePoint] = existing["provenance"]  # type: ignore[assignment]
        _union_provenance(provenance, line.provenance)

    nodes = tuple(
        GraphNode(
            id=str(item["id"]),
            name=str(item["name"]),
            statement=str(item["statement"]),
            aliases=tuple(item["aliases"]),  # type: ignore[arg-type]
            created_at=str(item["created_at"]),
            provenance=tuple(item["provenance"]),  # type: ignore[arg-type]
        )
        for item in node_acc.values()
    )

    chain_acc: dict[str, dict[str, object]] = {}
    ordered_keys: list[str] = []
    for line in ledgers.read_chains():
        key = chain_key(line.premises, line.conclusion)
        existing = chain_acc.get(key)
        if existing is None:
            ordered_keys.append(key)
            chain_acc[key] = {
                "id": line.id,
                "premises": tuple(line.premises),
                "conclusion": line.conclusion,
                "created_at": line.created_at,
                "provenance": list(line.provenance),
            }
        else:
            provenance = existing["provenance"]  # type: ignore[assignment]
            _union_provenance(provenance, line.provenance)

    chains = tuple(
        GraphChain(
            id=str(chain_acc[k]["id"]),
            premises=chain_acc[k]["premises"],  # type: ignore[arg-type]
            conclusion=str(chain_acc[k]["conclusion"]),
            created_at=str(chain_acc[k]["created_at"]),
            provenance=tuple(chain_acc[k]["provenance"]),  # type: ignore[arg-type]
        )
        for k in ordered_keys
    )
    return DerivedGraph(nodes=nodes, chains=chains)


def simplify_chains(lines: Sequence[GraphChain]) -> list[GraphChain]:
    """Strip redundant derivations via prefer-fewest-premises and transitive ancestry-cover."""
    if len(lines) < 2:
        return list(lines)

    groups: dict[str, list[GraphChain]] = {}
    for line in lines:
        key = chain_key(line.premises, line.conclusion)
        groups.setdefault(key, []).append(line)

    premises_of: dict[str, list[tuple[str, ...]]] = {}
    for line in lines:
        premises_of.setdefault(line.conclusion, []).append(line.premises)

    ancestry_memo: dict[str, set[str]] = {}

    def ancestry(node_id: str, visiting: set[str]) -> set[str]:
        memo = ancestry_memo.get(node_id)
        if memo is not None:
            return memo
        if node_id in visiting:
            return set()
        visiting.add(node_id)
        out: set[str] = set()
        for premises in premises_of.get(node_id, ()):
            for premise in premises:
                out.add(premise)
                out.update(ancestry(premise, visiting))
        visiting.remove(node_id)
        ancestry_memo[node_id] = out
        return out

    by_conclusion: dict[str, list[tuple[str, tuple[str, ...], str]]] = {}
    for key, bucket in groups.items():
        head = bucket[0]
        by_conclusion.setdefault(head.conclusion, []).append(
            (key, head.premises, head.created_at)
        )

    dropped_keys: set[str] = set()
    for candidates in by_conclusion.values():
        candidates.sort(key=lambda item: (len(item[1]), item[2], item[0]))
        kept: list[tuple[str, tuple[str, ...], str]] = []
        for cand_key, cand_premises, cand_created in candidates:
            cand_set = set(cand_premises)
            redundant = False
            for _, kept_premises, _ in kept:
                if all(p in cand_set for p in kept_premises):
                    redundant = True
                    break
                covered = set(kept_premises)
                for p in kept_premises:
                    covered.update(ancestry(p, set()))
                if all(p in covered for p in cand_premises):
                    redundant = True
                    break
            if redundant:
                dropped_keys.add(cand_key)
            else:
                kept.append((cand_key, cand_premises, cand_created))

    if not dropped_keys:
        return list(lines)
    return [
        line
        for line in lines
        if chain_key(line.premises, line.conclusion) not in dropped_keys
    ]


def merge_findings(
    chat_id: str,
    findings: SessionFindings,
    verdicts: AuditVerdicts,
    ledgers: GraphLedgerPort,
    *,
    folded_at: str,
    coverage: Sequence[CoverageEntry] | None = None,
    now_iso: str | None = None,
) -> EmissionStats:
    """Deterministically merge audited findings into the graph ledgers under lock."""
    with ledgers.lock():
        ledgers.ensure_format_stamp()
        now = now_iso or _utc_now_iso()
        existing_ids = {node.id for node in ledgers.read_nodes()}
        mapping: dict[str, str] = {}
        link_of = {link.id: link.link_to for link in verdicts.links}
        nodes_added = 0

        for prop in findings.propositions:
            if prop.id in mapping:
                continue
            points = (ProvenancePoint(chat_id=chat_id, message_id=prop.message_id or ""),)
            link_to = link_of.get(prop.id)
            if link_to is not None and link_to in existing_ids:
                graph_node_id = link_to
                ledgers.append_node(
                    GraphNode(
                        id=graph_node_id,
                        name=prop.name,
                        statement=prop.statement,
                        aliases=tuple(prop.aliases),
                        created_at=now,
                        provenance=points,
                    )
                )
            else:
                graph_node_id = new_graph_node_id()
                ledgers.append_node(
                    GraphNode(
                        id=graph_node_id,
                        name=prop.name,
                        statement=prop.statement,
                        aliases=tuple(prop.aliases),
                        created_at=now,
                        provenance=points,
                    )
                )
                nodes_added += 1
                existing_ids.add(graph_node_id)
            mapping[prop.id] = graph_node_id

        asserted_by_chat: set[str] = set()
        id_of_key: dict[str, str] = {}
        for line in ledgers.read_chains():
            key = chain_key(line.premises, line.conclusion)
            id_of_key.setdefault(key, line.id)
            if any(pt.chat_id == chat_id for pt in line.provenance):
                asserted_by_chat.add(key)

        def resolve(endpoint: str) -> str | None:
            if endpoint in mapping:
                return mapping[endpoint]
            if endpoint in existing_ids:
                return endpoint
            return None

        chains_added = 0

        def emit_chain(chain: ExtractedChain) -> None:
            nonlocal chains_added
            conclusion = resolve(chain.conclusion)
            if conclusion is None:
                return
            seen_premises: set[str] = set()
            premises: list[str] = []
            for raw_p in chain.premises:
                resolved = resolve(raw_p)
                if resolved is None or resolved == conclusion or resolved in seen_premises:
                    continue
                seen_premises.add(resolved)
                premises.append(resolved)
            if not premises:
                return
            key = chain_key(premises, conclusion)
            if key in asserted_by_chat:
                return
            arg_id = id_of_key.get(key) or new_graph_chain_id()
            ledgers.append_chain(
                GraphChain(
                    id=arg_id,
                    premises=tuple(premises),
                    conclusion=conclusion,
                    created_at=now,
                    provenance=(ProvenancePoint(chat_id=chat_id, message_id=""),),
                )
            )
            id_of_key[key] = arg_id
            asserted_by_chat.add(key)
            chains_added += 1

        for chain in findings.chains:
            emit_chain(chain)

        all_chains = ledgers.read_chains()
        kept_chains = simplify_chains(all_chains)
        dropped_chains = len(all_chains) - len(kept_chains)
        if dropped_chains > 0:
            ledgers.rewrite_chains(kept_chains)

        if coverage is not None:
            for entry in coverage:
                ledgers.append_coverage(entry)
        else:
            ledgers.append_checkpoint(SessionCheckpoint(chat_id=chat_id, folded_at=folded_at))

        return EmissionStats(
            nodes=nodes_added,
            chains=chains_added,
            dropped_chains=dropped_chains,
        )


def birth_session_of(node: GraphNode) -> str | None:
    return node.provenance[0].chat_id if node.provenance else None


def list_sessions(
    ledgers: GraphLedgerPort,
    session_meta: SessionMetadataPort | None = None,
) -> list[GraphSessionSummary]:
    """List birth sessions in descending updated/created order."""
    graph = get_graph(ledgers)
    counts: dict[str, int] = {}
    for node in graph.nodes:
        birth = birth_session_of(node)
        if birth is not None:
            counts[birth] = counts.get(birth, 0) + 1

    meta_by_id: dict[str, ChatRecord] = {}
    if session_meta is not None:
        for record in session_meta.list_chat_records():
            meta_by_id[record.id] = record

    entries: list[GraphSessionSummary] = []
    for session_id, prop_count in counts.items():
        rec = meta_by_id.get(session_id)
        entries.append(
            GraphSessionSummary(
                id=session_id,
                name=rec.title if rec else session_id,
                kind=rec.kind if rec else "chat",
                propositions=prop_count,
                created_at=rec.created_at if rec else None,
                updated_at=rec.updated_at if rec else None,
            )
        )

    entries.sort(key=lambda item: item.id)
    entries.sort(key=lambda item: item.created_at or "", reverse=True)
    entries.sort(key=lambda item: item.updated_at or "", reverse=True)
    return entries


def list_propositions(
    ledgers: GraphLedgerPort,
    *,
    chat_id: str | None = None,
    limit: int = 100,
) -> list[GraphNode]:
    """List merged propositions, optionally filtered by birth session."""
    nodes = list(get_graph(ledgers).nodes)
    if chat_id is not None:
        nodes = [node for node in nodes if birth_session_of(node) == chat_id]
    nodes.sort(key=lambda node: node.id)
    return nodes[: max(0, limit)]


def find_propositions(
    ledgers: GraphLedgerPort,
    query: str,
    *,
    limit: int = 20,
) -> list[GraphNode]:
    """Case-insensitive wildcard/substring/token search over propositions, ranked by specificity."""
    cleaned = query.strip()
    if not cleaned:
        return []
    nodes = get_graph(ledgers).nodes

    if "*" in cleaned:
        pattern = ".*".join(re.escape(part) for part in cleaned.casefold().split("*"))
        matcher = re.compile(pattern, re.DOTALL)
        matched = [
            node
            for node in nodes
            if any(
                matcher.fullmatch(text.casefold())
                for text in (node.name, node.statement, *node.aliases)
            )
        ]
        matched.sort(key=lambda node: node.id)
        return matched[: max(0, limit)]

    q_lower = cleaned.casefold()
    tokens = [tok for tok in re.findall(r"[a-z0-9]+", q_lower) if len(tok) >= 2]
    scored: list[tuple[int, str, GraphNode]] = []
    for node in nodes:
        name_l = node.name.casefold()
        stmt_l = node.statement.casefold()
        aliases_l = [a.casefold() for a in node.aliases]

        score = 0
        if name_l == q_lower or any(a == q_lower for a in aliases_l):
            score = 100
        elif q_lower in name_l:
            score = 80
        elif q_lower in stmt_l or any(q_lower in a for a in aliases_l):
            score = 60
        elif tokens:
            haystack = " ".join([name_l, stmt_l, *aliases_l])
            hits = sum(1 for tok in tokens if tok in haystack)
            if hits > 0:
                score = hits * 10

        if score > 0:
            scored.append((-score, node.id, node))

    scored.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in scored[: max(0, limit)]]
