"""Slash command router for /learn across CLI, Desktop, and messaging channels."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any, Protocol

if __package__ and "." in __package__:
    from ..ingestion.errors import IngestionError
    from ..ingestion.models import IngestedSource
    from ..store.graph import find_propositions, get_graph, list_propositions, list_sessions
    from ..store.models import ChatRecord, HermesSessionMeta, SourceRef
    from ..store.repository import GraphStore, IndexStore, SessionStore
    from .hooks import extract_sender_id
    from .prompts import format_plan_summary
else:
    from harness.hooks import extract_sender_id
    from harness.prompts import format_plan_summary
    from ingestion.errors import IngestionError
    from ingestion.models import IngestedSource
    from store.graph import find_propositions, get_graph, list_propositions, list_sessions
    from store.models import ChatRecord, HermesSessionMeta, SourceRef
    from store.repository import GraphStore, IndexStore, SessionStore

_RESERVED_SUBCOMMANDS = frozenset(
    {"help", "-h", "--help", "status", "pause", "end", "list", "graph", "resume"}
)


class CommandRuntimePort(Protocol):
    """Runtime services required by the /learn slash command router."""

    def get_stores(self) -> tuple[SessionStore, GraphStore, IndexStore]: ...

    def ingest_source(self, raw_input: str) -> IngestedSource: ...

    def trigger_extraction(self, chat_id: str) -> bool: ...

    def inject_message(
        self,
        content: str,
        *,
        session_key: str | None = None,
        origin: Mapping[str, Any] | None = None,
    ) -> bool: ...


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _extract_origin(source: Any) -> dict[str, Any] | None:
    if source is None:
        return None
    if hasattr(source, "to_dict") and callable(source.to_dict):
        raw = source.to_dict()
        return dict(raw) if isinstance(raw, Mapping) else None
    if isinstance(source, Mapping):
        return dict(source)
    return None


def _try_kickoff(
    runtime: CommandRuntimePort,
    prompt: str,
    *,
    session_key: str | None,
    source: Any,
) -> bool:
    if session_key:
        return runtime.inject_message(prompt, session_key=session_key)
    origin = _extract_origin(source)
    if origin is not None:
        return runtime.inject_message(prompt, origin=origin)
    return runtime.inject_message(prompt)


def _format_help() -> str:
    return (
        "LearnHarness commands:\n"
        "- /learn <topic|youtube-url|article-url> — Start a structured lesson (probe -> plan -> teach)\n"
        "- /learn resume [chat-id] — Resume your most recent or specified lesson\n"
        "- /learn status — Show active lesson state and Knowledge Graph counts\n"
        "- /learn pause — Pause the active lesson and return to normal Hermes chat\n"
        "- /learn end — Complete the active lesson and trigger Knowledge Graph extraction\n"
        "- /learn list — List recent LearnHarness lessons\n"
        "- /learn graph [query] — Summarize or search your Knowledge Graph\n"
        "- /learn help — Show this help"
    )


def _pause_bound_if_any(
    sessions: SessionStore,
    index: IndexStore,
    session_id: str,
    *,
    exclude_chat_id: str | None = None,
) -> None:
    if not session_id:
        return
    existing_id = index.get_active_chat_id(session_id)
    if not existing_id or existing_id == exclude_chat_id:
        return
    try:

        def _pause(rec: ChatRecord) -> ChatRecord:
            meta = rec.hermes or HermesSessionMeta()
            updated = HermesSessionMeta(
                schema_version=meta.schema_version,
                status="paused" if meta.status == "active" else meta.status,
                phase=meta.phase,
                turn_gate=None,
                last_platform=meta.last_platform,
                conversation_ids=meta.conversation_ids,
                source=meta.source,
                probe_summary=meta.probe_summary,
                pending_question=meta.pending_question,
                extra=meta.extra,
            )
            return ChatRecord(
                id=rec.id,
                title=rec.title,
                created_at=rec.created_at,
                updated_at=_utc_now_iso(),
                messages=rec.messages,
                version=rec.version,
                kind=rec.kind,
                tree=rec.tree,
                extractions=rec.extractions,
                hermes=updated,
                extra=rec.extra,
            )

        sessions.update_session(existing_id, _pause)
    except FileNotFoundError:
        pass
    index.unbind_conversation(session_id)


def handle_learn_command(
    runtime: CommandRuntimePort,
    raw_args: str,
    *,
    source: Any = None,
    session_id: str | None = None,
    session_key: str | None = None,
    platform: str | None = None,
    **kwargs: Any,
) -> str:
    """Route /learn subcommands across CLI, Desktop, and gateway channels."""
    del kwargs
    text = (raw_args or "").strip()
    if not text:
        return _format_help()

    parts = text.split(maxsplit=1)
    cmd = parts[0].lower()
    rest = parts[1].strip() if len(parts) > 1 else ""

    sid = (session_id or "").strip()
    plat = (platform or "").strip().lower()
    sender_id = extract_sender_id(source=source, session_key=session_key or "")

    if cmd in ("help", "-h", "--help"):
        return _format_help()

    sessions, graph_store, index = runtime.get_stores()

    if cmd == "status":
        graph = get_graph(graph_store)
        active_id = index.get_active_chat_id(sid) if sid else None
        if active_id:
            try:
                rec = sessions.get_session(active_id)
                meta = rec.hermes or HermesSessionMeta()
                lines = [
                    f"Active LearnHarness lesson: {rec.title} ({rec.id})",
                    f"Phase: {meta.phase} | Status: {meta.status}",
                ]
                if meta.source is not None:
                    lines.append(
                        f"Source: {meta.source.kind} ({meta.source.status}) — {meta.source.ref}"
                    )
                if rec.tree is not None:
                    lines.append(format_plan_summary(rec.tree, rec.messages, max_chars=800))
                lines.append(
                    f"Knowledge Graph: {len(graph.nodes)} proposition(s), {len(graph.chains)} chain(s)."
                )
                return "\n".join(lines)
            except FileNotFoundError:
                pass
        last_id = index.get_last_active_chat_id()
        hint = f" Most recent lesson: `{last_id}` (`/learn resume`)." if last_id else ""
        return (
            f"No active LearnHarness lesson in this session.{hint}\n"
            f"Knowledge Graph: {len(graph.nodes)} proposition(s), {len(graph.chains)} chain(s)."
        )

    if cmd == "pause":
        active_id = index.get_active_chat_id(sid) if sid else None
        if not active_id:
            return "No active LearnHarness lesson is bound to this session."
        try:

            def _pause(rec: ChatRecord) -> ChatRecord:
                meta = rec.hermes or HermesSessionMeta()
                updated = HermesSessionMeta(
                    schema_version=meta.schema_version,
                    status="paused",
                    phase=meta.phase,
                    turn_gate=None,
                    last_platform=meta.last_platform,
                    conversation_ids=meta.conversation_ids,
                    source=meta.source,
                    probe_summary=meta.probe_summary,
                    pending_question=meta.pending_question,
                    extra=meta.extra,
                )
                return ChatRecord(
                    id=rec.id,
                    title=rec.title,
                    created_at=rec.created_at,
                    updated_at=_utc_now_iso(),
                    messages=rec.messages,
                    version=rec.version,
                    kind=rec.kind,
                    tree=rec.tree,
                    extractions=rec.extractions,
                    hermes=updated,
                    extra=rec.extra,
                )

            rec = sessions.update_session(active_id, _pause)
            index.unbind_conversation(sid)
            index.set_last_active(active_id)
            return (
                f"Paused LearnHarness lesson `{rec.id}` ({rec.title}, phase: {rec.hermes.phase}).\n"
                "Normal Hermes chat is active. Run `/learn resume` anytime to continue."
            )
        except FileNotFoundError:
            index.unbind_conversation(sid)
            return "Active lesson record was missing; unbound this session."

    if cmd == "end":
        active_id = index.get_active_chat_id(sid) if sid else None
        if not active_id:
            return "No active LearnHarness lesson is bound to this session."
        try:

            def _complete(rec: ChatRecord) -> ChatRecord:
                meta = rec.hermes or HermesSessionMeta()
                updated = HermesSessionMeta(
                    schema_version=meta.schema_version,
                    status="completed",
                    phase=meta.phase,
                    turn_gate=None,
                    last_platform=meta.last_platform,
                    conversation_ids=meta.conversation_ids,
                    source=meta.source,
                    probe_summary=meta.probe_summary,
                    pending_question=None,
                    extra=meta.extra,
                )
                return ChatRecord(
                    id=rec.id,
                    title=rec.title,
                    created_at=rec.created_at,
                    updated_at=_utc_now_iso(),
                    messages=rec.messages,
                    version=rec.version,
                    kind=rec.kind,
                    tree=rec.tree,
                    extractions=rec.extractions,
                    hermes=updated,
                    extra=rec.extra,
                )

            rec = sessions.update_session(active_id, _complete)
        except FileNotFoundError:
            index.unbind_conversation(sid)
            return "Active lesson record was missing; unbound this session."

        index.unbind_conversation(sid)
        triggered = False
        try:
            triggered = bool(runtime.trigger_extraction(active_id))
        except Exception:
            triggered = False
        bg_note = (
            "Background Knowledge Graph extraction started."
            if triggered
            else "Knowledge Graph extraction skipped."
        )
        return f"Completed LearnHarness lesson `{rec.id}` ({rec.title}). {bg_note}"

    if cmd == "list":
        records = sessions.list_chat_records()[:15]
        if not records:
            return "No LearnHarness lessons yet. Start one with `/learn <topic|url>`."
        lines = ["Recent LearnHarness lessons:"]
        for rec in records:
            meta = rec.hermes or HermesSessionMeta()
            lines.append(
                f"- `{rec.id}` | {rec.title} | status={meta.status} | phase={meta.phase} | updated={rec.updated_at}"
            )
        return "\n".join(lines)

    if cmd == "graph":
        if rest:
            matches = find_propositions(graph_store, rest, limit=10)
            if not matches:
                return f"No Knowledge Graph propositions matched `{rest}`."
            lines = [f"Knowledge Graph matches for `{rest}`:"]
            for node in matches:
                lines.append(f"- `{node.id}` **{node.name}**: {node.statement}")
            return "\n".join(lines)
        graph = get_graph(graph_store)
        sess_list = list_sessions(graph_store, sessions)
        recent = list_propositions(graph_store, limit=8)
        lines = [
            f"Knowledge Graph: {len(graph.nodes)} proposition(s), {len(graph.chains)} chain(s), {len(sess_list)} session(s)."
        ]
        for node in recent:
            lines.append(f"- `{node.id}` **{node.name}**: {node.statement}")
        return "\n".join(lines)

    if cmd == "resume":
        target_id = rest or (index.get_last_active_chat_id() or "")
        if not target_id:
            return "No LearnHarness lesson found to resume. Start one with `/learn <topic|url>`."
        _pause_bound_if_any(sessions, index, sid, exclude_chat_id=target_id)
        try:

            def _resume(rec: ChatRecord) -> ChatRecord:
                meta = rec.hermes or HermesSessionMeta()
                convs = list(meta.conversation_ids)
                if sid and sid not in convs:
                    convs.append(sid)
                updated = HermesSessionMeta(
                    schema_version=meta.schema_version,
                    status="active",
                    phase=meta.phase,
                    turn_gate=None,
                    last_platform=plat or meta.last_platform,
                    conversation_ids=tuple(convs),
                    source=meta.source,
                    probe_summary=meta.probe_summary,
                    pending_question=meta.pending_question,
                    extra=meta.extra,
                )
                return ChatRecord(
                    id=rec.id,
                    title=rec.title,
                    created_at=rec.created_at,
                    updated_at=_utc_now_iso(),
                    messages=rec.messages,
                    version=rec.version,
                    kind=rec.kind,
                    tree=rec.tree,
                    extractions=rec.extractions,
                    hermes=updated,
                    extra=rec.extra,
                )

            rec = sessions.update_session(target_id, _resume)
        except FileNotFoundError:
            return f"LearnHarness lesson `{target_id}` not found."

        if sid:
            index.bind_conversation(sid, rec.id)
        else:
            index.set_pending_sender(plat, sender_id, rec.id)

        meta = rec.hermes or HermesSessionMeta()
        lines = [f"Resumed LearnHarness lesson `{rec.id}`: {rec.title} (phase: {meta.phase})."]
        if rec.tree is not None:
            lines.append(format_plan_summary(rec.tree, rec.messages, max_chars=800))
        if meta.pending_question and meta.pending_question.get("question"):
            lines.append(f"Pending question: {meta.pending_question['question']}")

        kicked = _try_kickoff(
            runtime,
            f"Resume LearnHarness lesson {rec.id} ({rec.title}) in {meta.phase} phase.",
            session_key=session_key,
            source=source,
        )
        if kicked:
            lines.append("Starting your next turn now.")
        else:
            lines.append("Reply to continue the lesson.")
        return "\n".join(lines)

    # Default: /learn <topic|url>
    try:
        ingested = runtime.ingest_source(text)
    except IngestionError as exc:
        return f"Could not start LearnHarness lesson: {exc}"

    _pause_bound_if_any(sessions, index, sid)
    source_ref = SourceRef(
        kind=ingested.kind,
        ref=ingested.ref,
        title=ingested.title,
        ingested_at=ingested.fetched_at,
        brief=ingested.excerpt,
        status=ingested.status,
        warning=ingested.warning or "",
    )
    meta = HermesSessionMeta(
        status="active",
        phase="probe",
        turn_gate=None,
        last_platform=plat or None,
        conversation_ids=(sid,) if sid else (),
        source=source_ref,
    )
    rec = sessions.create_session(ingested.title, kind="teach", hermes=meta)
    if sid:
        index.bind_conversation(sid, rec.id)
    else:
        index.set_pending_sender(plat, sender_id, rec.id)

    prior_hits = find_propositions(graph_store, ingested.title, limit=6)
    kicked = _try_kickoff(
        runtime,
        f"Begin LearnHarness lesson `{rec.id}` on: {ingested.title}. Start probing now.",
        session_key=session_key,
        source=source,
    )
    lines = [
        f"Started LearnHarness lesson `{rec.id}`: {ingested.title}",
        f"Phase: probe | Source: {ingested.kind} ({ingested.status}) | Prior Knowledge Graph hits: {len(prior_hits)}",
    ]
    if ingested.warning:
        lines.append(f"Note: {ingested.warning}")
    lines.append("Probing started automatically." if kicked else "Send a reply to start probing.")
    return "\n".join(lines)
