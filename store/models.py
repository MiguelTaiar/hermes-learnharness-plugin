"""Immutable data models matching LearnHarness v1 contracts and Hermes metadata."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class PlanNode:
    id: str
    title: str
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"id": self.id, "title": self.title}
        if self.summary:
            out["summary"] = self.summary
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PlanNode:
        return cls(
            id=str(data["id"]),
            title=str(data["title"]),
            summary=str(data.get("summary", "")),
        )


@dataclass(frozen=True, slots=True)
class PlanEdge:
    from_id: str
    to_id: str

    def to_dict(self) -> dict[str, str]:
        return {"from": self.from_id, "to": self.to_id}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PlanEdge:
        return cls(from_id=str(data["from"]), to_id=str(data["to"]))


@dataclass(frozen=True, slots=True)
class PlanTree:
    nodes: tuple[PlanNode, ...]
    edges: tuple[PlanEdge, ...]
    version: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodes": [node.to_dict() for node in self.nodes],
            "edges": [edge.to_dict() for edge in self.edges],
            "version": self.version,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PlanTree:
        return cls(
            nodes=tuple(PlanNode.from_dict(n) for n in data.get("nodes", [])),
            edges=tuple(PlanEdge.from_dict(e) for e in data.get("edges", [])),
            version=int(data.get("version", 1)),
        )


@dataclass(frozen=True, slots=True)
class DerivedPlanStatuses:
    current: str | None
    visited: frozenset[str]


@dataclass(frozen=True, slots=True)
class ProvenancePoint:
    chat_id: str
    message_id: str = ""

    def to_dict(self) -> dict[str, str]:
        return {"chatId": self.chat_id, "messageId": self.message_id}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProvenancePoint:
        return cls(
            chat_id=str(data["chatId"]),
            message_id=str(data.get("messageId", "")),
        )


@dataclass(frozen=True, slots=True)
class GraphNode:
    id: str
    name: str
    statement: str
    aliases: tuple[str, ...]
    created_at: str
    provenance: tuple[ProvenancePoint, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "statement": self.statement,
            "aliases": list(self.aliases),
            "createdAt": self.created_at,
            "provenance": [pt.to_dict() for pt in self.provenance],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GraphNode:
        return cls(
            id=str(data["id"]),
            name=str(data["name"]),
            statement=str(data["statement"]),
            aliases=tuple(str(a) for a in data.get("aliases", [])),
            created_at=str(data["createdAt"]),
            provenance=tuple(ProvenancePoint.from_dict(pt) for pt in data.get("provenance", [])),
        )


@dataclass(frozen=True, slots=True)
class GraphChain:
    id: str
    premises: tuple[str, ...]
    conclusion: str
    created_at: str
    provenance: tuple[ProvenancePoint, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "premises": list(self.premises),
            "conclusion": self.conclusion,
            "createdAt": self.created_at,
            "provenance": [pt.to_dict() for pt in self.provenance],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GraphChain:
        return cls(
            id=str(data["id"]),
            premises=tuple(str(p) for p in data["premises"]),
            conclusion=str(data["conclusion"]),
            created_at=str(data["createdAt"]),
            provenance=tuple(ProvenancePoint.from_dict(pt) for pt in data.get("provenance", [])),
        )


@dataclass(frozen=True, slots=True)
class CoverageEntry:
    chat_id: str
    message_id: str
    fp: str
    tokens: int
    extracted_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "chatId": self.chat_id,
            "messageId": self.message_id,
            "fp": self.fp,
            "tokens": self.tokens,
            "extractedAt": self.extracted_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CoverageEntry:
        return cls(
            chat_id=str(data["chatId"]),
            message_id=str(data["messageId"]),
            fp=str(data["fp"]),
            tokens=int(data["tokens"]),
            extracted_at=str(data["extractedAt"]),
        )


@dataclass(frozen=True, slots=True)
class SessionCheckpoint:
    chat_id: str
    folded_at: str

    def to_dict(self) -> dict[str, str]:
        return {"chatId": self.chat_id, "foldedAt": self.folded_at}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SessionCheckpoint:
        return cls(chat_id=str(data["chatId"]), folded_at=str(data["foldedAt"]))


@dataclass(frozen=True, slots=True)
class ExtractedProposition:
    id: str
    name: str
    statement: str
    aliases: tuple[str, ...] = ()
    message_id: str | None = None


@dataclass(frozen=True, slots=True)
class ExtractedChain:
    premises: tuple[str, ...]
    conclusion: str


@dataclass(frozen=True, slots=True)
class SessionFindings:
    propositions: tuple[ExtractedProposition, ...]
    chains: tuple[ExtractedChain, ...]


@dataclass(frozen=True, slots=True)
class AuditLink:
    id: str
    link_to: str | None = None


@dataclass(frozen=True, slots=True)
class AuditVerdicts:
    links: tuple[AuditLink, ...]


@dataclass(frozen=True, slots=True)
class EmissionStats:
    nodes: int = 0
    chains: int = 0
    dropped_chains: int = 0


@dataclass(frozen=True, slots=True)
class DerivedGraph:
    nodes: tuple[GraphNode, ...]
    chains: tuple[GraphChain, ...]


@dataclass(frozen=True, slots=True)
class GraphSessionSummary:
    id: str
    name: str
    kind: str
    propositions: int
    created_at: str | None
    updated_at: str | None


@dataclass(frozen=True, slots=True)
class SourceRef:
    kind: str
    ref: str
    title: str
    ingested_at: str
    brief: str = ""
    status: str = "ok"
    warning: str = ""

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "kind": self.kind,
            "ref": self.ref,
            "title": self.title,
            "ingestedAt": self.ingested_at,
            "brief": self.brief,
            "status": self.status,
        }
        if self.warning:
            out["warning"] = self.warning
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SourceRef:
        return cls(
            kind=str(data.get("kind", "topic")),
            ref=str(data.get("ref", "")),
            title=str(data.get("title", "")),
            ingested_at=str(data.get("ingestedAt", "")),
            brief=str(data.get("brief", "")),
            status=str(data.get("status", "ok")),
            warning=str(data.get("warning", "")),
        )


@dataclass(frozen=True, slots=True)
class HermesSessionMeta:
    schema_version: int = 1
    status: str = "active"
    phase: str = "probe"
    turn_gate: str | None = None
    last_platform: str | None = None
    conversation_ids: tuple[str, ...] = ()
    source: SourceRef | None = None
    probe_summary: str | None = None
    pending_question: dict[str, Any] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out = dict(self.extra)
        out.update(
            {
                "schemaVersion": self.schema_version,
                "status": self.status,
                "phase": self.phase,
                "turnGate": self.turn_gate,
                "lastPlatform": self.last_platform,
                "conversationIds": list(self.conversation_ids),
                "source": self.source.to_dict() if self.source is not None else None,
                "probeSummary": self.probe_summary,
                "pendingQuestion": self.pending_question,
            }
        )
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HermesSessionMeta:
        known = {
            "schemaVersion",
            "status",
            "phase",
            "turnGate",
            "lastPlatform",
            "conversationIds",
            "source",
            "probeSummary",
            "pendingQuestion",
        }
        extra = {k: v for k, v in data.items() if k not in known}
        raw_source = data.get("source")
        source = SourceRef.from_dict(raw_source) if isinstance(raw_source, dict) else None
        raw_pending = data.get("pendingQuestion")
        pending = dict(raw_pending) if isinstance(raw_pending, dict) else None
        return cls(
            schema_version=int(data.get("schemaVersion", 1)),
            status=str(data.get("status", "active")),
            phase=str(data.get("phase", "probe")),
            turn_gate=data.get("turnGate"),
            last_platform=data.get("lastPlatform"),
            conversation_ids=tuple(str(c) for c in data.get("conversationIds", [])),
            source=source,
            probe_summary=data.get("probeSummary"),
            pending_question=pending,
            extra=extra,
        )


@dataclass(frozen=True, slots=True)
class ChatRecord:
    id: str
    title: str
    created_at: str
    updated_at: str
    messages: tuple[dict[str, Any], ...]
    version: int = 1
    kind: str = "teach"
    tree: PlanTree | None = None
    extractions: tuple[dict[str, Any], ...] = ()
    hermes: HermesSessionMeta | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out = dict(self.extra)
        out.update(
            {
                "version": self.version,
                "id": self.id,
                "title": self.title,
                "createdAt": self.created_at,
                "updatedAt": self.updated_at,
                "kind": self.kind,
                "messages": list(self.messages),
            }
        )
        if self.tree is not None:
            out["tree"] = self.tree.to_dict()
        else:
            out.pop("tree", None)
        if self.extractions or "extractions" in self.extra:
            out["extractions"] = list(self.extractions)
        else:
            out["extractions"] = []
        if self.hermes is not None:
            out["hermes"] = self.hermes.to_dict()
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ChatRecord:
        known = {
            "version",
            "id",
            "title",
            "createdAt",
            "updatedAt",
            "kind",
            "messages",
            "tree",
            "extractions",
            "hermes",
        }
        extra = {k: v for k, v in data.items() if k not in known}
        raw_tree = data.get("tree")
        tree = PlanTree.from_dict(raw_tree) if isinstance(raw_tree, dict) else None
        raw_hermes = data.get("hermes")
        hermes = HermesSessionMeta.from_dict(raw_hermes) if isinstance(raw_hermes, dict) else None
        return cls(
            id=str(data["id"]),
            title=str(data["title"]),
            created_at=str(data["createdAt"]),
            updated_at=str(data["updatedAt"]),
            messages=tuple(dict(m) for m in data.get("messages", [])),
            version=int(data.get("version", 1)),
            kind=str(data.get("kind", "teach")),
            tree=tree,
            extractions=tuple(dict(e) for e in data.get("extractions", [])),
            hermes=hermes,
            extra=extra,
        )
