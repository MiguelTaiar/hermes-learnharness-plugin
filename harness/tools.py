"""Handlers for all 9 LearnHarness lh_* tools (always return JSON strings, never raise)."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import Any, Protocol

if __package__ and "." in __package__:
    from ..ingestion.errors import IngestionError
    from ..ingestion.models import IngestedSource
    from ..store.errors import PlanTreeError
    from ..store.graph import find_propositions, get_graph, list_propositions, list_sessions
    from ..store.models import ChatRecord, HermesSessionMeta, SourceRef
    from ..store.plan import create_tree, parse_mermaid_plan
    from ..store.repository import GraphStore, IndexStore, SessionStore
    from .prompts import format_plan_summary
    from .state_machine import Phase, evaluate_tool_gate, validate_teach_node_id
else:
    from harness.prompts import format_plan_summary
    from harness.state_machine import Phase, evaluate_tool_gate, validate_teach_node_id
    from ingestion.errors import IngestionError
    from ingestion.models import IngestedSource
    from store.errors import PlanTreeError
    from store.graph import find_propositions, get_graph, list_propositions, list_sessions
    from store.models import ChatRecord, HermesSessionMeta, SourceRef
    from store.plan import create_tree, parse_mermaid_plan
    from store.repository import GraphStore, IndexStore, SessionStore


class ToolRuntimePort(Protocol):
    """Runtime services required by lh_* tool handlers."""

    def get_stores(self) -> tuple[SessionStore, GraphStore, IndexStore]: ...

    def ingest_source(self, raw_input: str) -> IngestedSource: ...

    def trigger_extraction(self, chat_id: str) -> bool: ...


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _json_response(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False)


def resolve_session_id(kwargs: Mapping[str, Any]) -> str:
    """Resolve the active Hermes session identifier from tool/hook kwargs."""
    for key in ("session_id", "task_id", "conversation_id"):
        val = kwargs.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _with_hermes_meta(
    record: ChatRecord,
    hermes: HermesSessionMeta,
    *,
    tree: Any = ...,
    updated_at: str | None = None,
) -> ChatRecord:
    return ChatRecord(
        id=record.id,
        title=record.title,
        created_at=record.created_at,
        updated_at=updated_at or _utc_now_iso(),
        messages=record.messages,
        version=record.version,
        kind=record.kind,
        tree=record.tree if tree is ... else tree,
        extractions=record.extractions,
        hermes=hermes,
        extra=record.extra,
    )


def _pause_existing_session(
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
            return _with_hermes_meta(rec, updated)

        sessions.update_session(existing_id, _pause)
    except FileNotFoundError:
        pass
    index.unbind_conversation(session_id)


def _active_record_for_session(
    sessions: SessionStore,
    index: IndexStore,
    session_id: str,
) -> tuple[str | None, ChatRecord | None]:
    if not session_id:
        return None, None
    chat_id = index.get_active_chat_id(session_id)
    if not chat_id:
        return None, None
    try:
        rec = sessions.get_session(chat_id)
    except FileNotFoundError:
        index.unbind_conversation(session_id)
        return None, None
    if rec.hermes is None or rec.hermes.status != "active":
        return None, None
    return chat_id, rec


def _phase_of(record: ChatRecord | None) -> Phase | None:
    if record is None or record.hermes is None or record.hermes.status != "active":
        return None
    p = record.hermes.phase
    if p in ("probe", "plan", "teach"):
        return p  # type: ignore[return-value]
    return "probe"


def build_tool_handlers(runtime: ToolRuntimePort) -> dict[str, Callable[..., str]]:
    """Build all 9 lh_* tool handlers bound to runtime."""

    def lh_start_session(args: dict[str, Any], **kwargs: Any) -> str:
        try:
            raw_input = str((args or {}).get("input") or "").strip()
            if not raw_input:
                return _json_response(
                    {"ok": False, "error": "lh_start_session requires a non-empty `input`."}
                )
            explicit_title = str((args or {}).get("title") or "").strip()
            session_id = resolve_session_id(kwargs)
            platform = str(kwargs.get("platform") or "").strip() or None

            try:
                ingested = runtime.ingest_source(raw_input)
            except IngestionError as exc:
                return _json_response({"ok": False, "error": str(exc)})

            sessions, graph_store, index = runtime.get_stores()
            _pause_existing_session(sessions, index, session_id)

            title = explicit_title or ingested.title
            source_ref = SourceRef(
                kind=ingested.kind,
                ref=ingested.ref,
                title=ingested.title,
                ingested_at=ingested.fetched_at,
                brief=ingested.excerpt,
                status=ingested.status,
                warning=ingested.warning or "",
            )
            conv_ids = (session_id,) if session_id else ()
            meta = HermesSessionMeta(
                status="active",
                phase="probe",
                turn_gate=None,
                last_platform=platform,
                conversation_ids=conv_ids,
                source=source_ref,
            )
            record = sessions.create_session(title, kind="teach", hermes=meta)
            if session_id:
                index.bind_conversation(session_id, record.id)
            else:
                index.set_last_active(record.id)

            prior_hits = find_propositions(graph_store, title, limit=8)
            return _json_response(
                {
                    "ok": True,
                    "chat_id": record.id,
                    "title": record.title,
                    "phase": "probe",
                    "source": {
                        "kind": ingested.kind,
                        "ref": ingested.ref,
                        "status": ingested.status,
                        "warning": ingested.warning,
                        "char_count": ingested.char_count,
                        "truncated": ingested.truncated,
                    },
                    "prior_graph": [
                        {"id": n.id, "name": n.name, "statement": n.statement}
                        for n in prior_hits
                    ],
                }
            )
        except Exception as exc:
            return _json_response({"ok": False, "error": str(exc)})

    def lh_resume_session(args: dict[str, Any], **kwargs: Any) -> str:
        try:
            sessions, _, index = runtime.get_stores()
            session_id = resolve_session_id(kwargs)
            platform = str(kwargs.get("platform") or "").strip() or None
            target_id = str((args or {}).get("chat_id") or "").strip()
            if not target_id:
                target_id = index.get_last_active_chat_id() or ""
            if not target_id:
                return _json_response(
                    {
                        "ok": False,
                        "error": "No prior LearnHarness lesson found to resume. Start one with lh_start_session.",
                    }
                )

            _pause_existing_session(sessions, index, session_id, exclude_chat_id=target_id)

            def _resume(rec: ChatRecord) -> ChatRecord:
                meta = rec.hermes or HermesSessionMeta()
                convs = list(meta.conversation_ids)
                if session_id and session_id not in convs:
                    convs.append(session_id)
                updated = HermesSessionMeta(
                    schema_version=meta.schema_version,
                    status="active",
                    phase=meta.phase,
                    turn_gate=None,
                    last_platform=platform or meta.last_platform,
                    conversation_ids=tuple(convs),
                    source=meta.source,
                    probe_summary=meta.probe_summary,
                    pending_question=meta.pending_question,
                    extra=meta.extra,
                )
                return _with_hermes_meta(rec, updated)

            try:
                record = sessions.update_session(target_id, _resume)
            except FileNotFoundError:
                return _json_response(
                    {"ok": False, "error": f"LearnHarness session not found: {target_id}"}
                )

            if session_id:
                index.bind_conversation(session_id, record.id)
            else:
                index.set_last_active(record.id)

            plan_summary = (
                format_plan_summary(record.tree, record.messages) if record.tree is not None else ""
            )
            meta = record.hermes or HermesSessionMeta()
            return _json_response(
                {
                    "ok": True,
                    "chat_id": record.id,
                    "title": record.title,
                    "phase": meta.phase,
                    "plan_summary": plan_summary,
                    "probe_summary": meta.probe_summary,
                    "pending_question": meta.pending_question,
                }
            )
        except Exception as exc:
            return _json_response({"ok": False, "error": str(exc)})

    def lh_pause_session(args: dict[str, Any], **kwargs: Any) -> str:
        try:
            del args
            sessions, _, index = runtime.get_stores()
            session_id = resolve_session_id(kwargs)
            chat_id, rec = _active_record_for_session(sessions, index, session_id)
            if not chat_id or rec is None:
                return _json_response(
                    {
                        "ok": False,
                        "error": "No active LearnHarness lesson is bound to this session.",
                    }
                )

            def _pause(cur: ChatRecord) -> ChatRecord:
                meta = cur.hermes or HermesSessionMeta()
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
                return _with_hermes_meta(cur, updated)

            sessions.update_session(chat_id, _pause)
            index.unbind_conversation(session_id)
            index.set_last_active(chat_id)
            return _json_response(
                {
                    "ok": True,
                    "chat_id": chat_id,
                    "status": "paused",
                    "message": "Lesson paused. Normal Hermes chat is active; use /learn resume to continue.",
                }
            )
        except Exception as exc:
            return _json_response({"ok": False, "error": str(exc)})

    def lh_complete_session(args: dict[str, Any], **kwargs: Any) -> str:
        try:
            sessions, _, index = runtime.get_stores()
            session_id = resolve_session_id(kwargs)
            chat_id, rec = _active_record_for_session(sessions, index, session_id)
            gate = evaluate_tool_gate(
                tool_name="lh_complete_session",
                phase=_phase_of(rec),
                has_tree=rec is not None and rec.tree is not None,
                turn_gate=rec.hermes.turn_gate if rec and rec.hermes else None,
            )
            if not gate.allowed or not chat_id or rec is None:
                return _json_response(
                    {"ok": False, "error": gate.block_message or "No active lesson."}
                )

            summary = str((args or {}).get("summary") or "").strip()

            def _complete(cur: ChatRecord) -> ChatRecord:
                meta = cur.hermes or HermesSessionMeta()
                extra = dict(meta.extra)
                if summary:
                    extra["completionSummary"] = summary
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
                    extra=extra,
                )
                return _with_hermes_meta(cur, updated)

            sessions.update_session(chat_id, _complete)
            index.unbind_conversation(session_id)

            triggered = False
            try:
                triggered = bool(runtime.trigger_extraction(chat_id))
            except Exception:
                triggered = False

            return _json_response(
                {
                    "ok": True,
                    "chat_id": chat_id,
                    "status": "completed",
                    "extraction_triggered": triggered,
                }
            )
        except Exception as exc:
            return _json_response({"ok": False, "error": str(exc)})

    def lh_graph_lookup(args: dict[str, Any], **kwargs: Any) -> str:
        try:
            del kwargs
            sessions, graph_store, _ = runtime.get_stores()
            query = str((args or {}).get("query") or "").strip()
            raw_limit = (args or {}).get("limit", 10)
            try:
                limit = max(1, min(50, int(raw_limit)))
            except (TypeError, ValueError):
                limit = 10

            if query:
                matches = find_propositions(graph_store, query, limit=limit)
                return _json_response(
                    {
                        "ok": True,
                        "query": query,
                        "matches": [
                            {
                                "id": n.id,
                                "name": n.name,
                                "statement": n.statement,
                                "aliases": list(n.aliases),
                            }
                            for n in matches
                        ],
                    }
                )

            graph = get_graph(graph_store)
            props = list_propositions(graph_store, limit=limit)
            sess_summaries = list_sessions(graph_store, sessions)[:limit]
            return _json_response(
                {
                    "ok": True,
                    "proposition_count": len(graph.nodes),
                    "chain_count": len(graph.chains),
                    "sessions": [
                        {
                            "id": s.id,
                            "name": s.name,
                            "propositions": s.propositions,
                            "updated_at": s.updated_at,
                        }
                        for s in sess_summaries
                    ],
                    "propositions": [
                        {
                            "id": n.id,
                            "name": n.name,
                            "statement": n.statement,
                            "aliases": list(n.aliases),
                        }
                        for n in props
                    ],
                }
            )
        except Exception as exc:
            return _json_response({"ok": False, "error": str(exc)})

    def lh_probe_question(args: dict[str, Any], **kwargs: Any) -> str:
        try:
            sessions, _, index = runtime.get_stores()
            session_id = resolve_session_id(kwargs)
            chat_id, rec = _active_record_for_session(sessions, index, session_id)
            gate = evaluate_tool_gate(
                tool_name="lh_probe_question",
                phase=_phase_of(rec),
                has_tree=rec is not None and rec.tree is not None,
                turn_gate=rec.hermes.turn_gate if rec and rec.hermes else None,
            )
            if not gate.allowed or not chat_id or rec is None:
                return _json_response(
                    {"ok": False, "error": gate.block_message or "No active lesson."}
                )

            question = str((args or {}).get("question") or "").strip()
            if not question:
                return _json_response(
                    {"ok": False, "error": "lh_probe_question requires a non-empty `question`."}
                )
            strands = (args or {}).get("target_strands") or []
            why = str((args or {}).get("why") or "").strip()
            pending = {
                "kind": "probe",
                "question": question,
                "target_strands": [str(s) for s in strands] if isinstance(strands, list) else [],
                "why": why,
            }

            def _record_q(cur: ChatRecord) -> ChatRecord:
                meta = cur.hermes or HermesSessionMeta()
                updated = HermesSessionMeta(
                    schema_version=meta.schema_version,
                    status=meta.status,
                    phase="probe",
                    turn_gate="awaiting_probe_answer",
                    last_platform=meta.last_platform,
                    conversation_ids=meta.conversation_ids,
                    source=meta.source,
                    probe_summary=meta.probe_summary,
                    pending_question=pending,
                    extra=meta.extra,
                )
                return _with_hermes_meta(cur, updated)

            sessions.update_session(chat_id, _record_q)
            return _json_response(
                {
                    "ok": True,
                    "chat_id": chat_id,
                    "phase": "probe",
                    "turn_gate": "awaiting_probe_answer",
                }
            )
        except Exception as exc:
            return _json_response({"ok": False, "error": str(exc)})

    def lh_probe_done(args: dict[str, Any], **kwargs: Any) -> str:
        try:
            sessions, _, index = runtime.get_stores()
            session_id = resolve_session_id(kwargs)
            chat_id, rec = _active_record_for_session(sessions, index, session_id)
            gate = evaluate_tool_gate(
                tool_name="lh_probe_done",
                phase=_phase_of(rec),
                has_tree=rec is not None and rec.tree is not None,
                turn_gate=rec.hermes.turn_gate if rec and rec.hermes else None,
            )
            if not gate.allowed or not chat_id or rec is None:
                return _json_response(
                    {"ok": False, "error": gate.block_message or "No active lesson."}
                )

            goal = str((args or {}).get("goal") or "").strip()
            summary = str((args or {}).get("summary") or "").strip()
            if not goal or not summary:
                return _json_response(
                    {
                        "ok": False,
                        "error": "lh_probe_done requires non-empty `goal` and `summary`.",
                    }
                )

            held = (args or {}).get("foundations_held") or []
            gaps = (args or {}).get("gaps") or []
            parts = [f"Goal: {goal}", f"Summary: {summary}"]
            if isinstance(held, list) and held:
                parts.append("Foundations held: " + "; ".join(str(x) for x in held))
            if isinstance(gaps, list) and gaps:
                parts.append("Gaps / uncertainties: " + "; ".join(str(x) for x in gaps))
            probe_summary = "\n".join(parts)

            def _finish_probe(cur: ChatRecord) -> ChatRecord:
                meta = cur.hermes or HermesSessionMeta()
                updated = HermesSessionMeta(
                    schema_version=meta.schema_version,
                    status=meta.status,
                    phase="plan",
                    turn_gate=None,
                    last_platform=meta.last_platform,
                    conversation_ids=meta.conversation_ids,
                    source=meta.source,
                    probe_summary=probe_summary,
                    pending_question=None,
                    extra=meta.extra,
                )
                return _with_hermes_meta(cur, updated)

            sessions.update_session(chat_id, _finish_probe)
            return _json_response(
                {
                    "ok": True,
                    "chat_id": chat_id,
                    "phase": "plan",
                    "next_step": "Author the lesson plan with lh_plan_init.",
                }
            )
        except Exception as exc:
            return _json_response({"ok": False, "error": str(exc)})

    def lh_plan_init(args: dict[str, Any], **kwargs: Any) -> str:
        try:
            sessions, _, index = runtime.get_stores()
            session_id = resolve_session_id(kwargs)
            chat_id, rec = _active_record_for_session(sessions, index, session_id)
            phase = _phase_of(rec)
            gate = evaluate_tool_gate(
                tool_name="lh_plan_init",
                phase=phase,
                has_tree=rec is not None and rec.tree is not None,
                turn_gate=rec.hermes.turn_gate if rec and rec.hermes else None,
            )
            if not gate.allowed or not chat_id or rec is None:
                return _json_response(
                    {"ok": False, "error": gate.block_message or "No active lesson."}
                )

            mermaid = str((args or {}).get("mermaid") or "").strip()
            if not mermaid:
                return _json_response(
                    {"ok": False, "errors": ["lh_plan_init requires a non-empty `mermaid` block."]}
                )

            parsed = parse_mermaid_plan(mermaid)
            if not parsed.ok or parsed.plan is None:
                return _json_response({"ok": False, "errors": list(parsed.problems)})

            prev_version = rec.tree.version if rec.tree is not None else 0
            try:
                tree = create_tree(
                    parsed.plan.nodes,
                    parsed.plan.edges,
                    previous_version=prev_version,
                )
            except PlanTreeError as exc:
                return _json_response({"ok": False, "errors": [str(exc)]})

            approach = str((args or {}).get("approach") or "").strip()

            def _save_plan(cur: ChatRecord) -> ChatRecord:
                meta = cur.hermes or HermesSessionMeta()
                extra = dict(meta.extra)
                if approach:
                    extra["planApproach"] = approach
                new_gate = "awaiting_plan_confirmation" if meta.phase == "plan" else meta.turn_gate
                updated = HermesSessionMeta(
                    schema_version=meta.schema_version,
                    status=meta.status,
                    phase=meta.phase,
                    turn_gate=new_gate,
                    last_platform=meta.last_platform,
                    conversation_ids=meta.conversation_ids,
                    source=meta.source,
                    probe_summary=meta.probe_summary,
                    pending_question=meta.pending_question,
                    extra=extra,
                )
                return _with_hermes_meta(cur, updated, tree=tree)

            sessions.update_session(chat_id, _save_plan)
            return _json_response(
                {
                    "ok": True,
                    "chat_id": chat_id,
                    "version": tree.version,
                    "phase": phase,
                    "awaiting_confirmation": phase == "plan",
                    "nodes": [n.to_dict() for n in tree.nodes],
                    "edges": [e.to_dict() for e in tree.edges],
                }
            )
        except Exception as exc:
            return _json_response({"ok": False, "error": str(exc)})

    def lh_teach_question(args: dict[str, Any], **kwargs: Any) -> str:
        try:
            sessions, _, index = runtime.get_stores()
            session_id = resolve_session_id(kwargs)
            chat_id, rec = _active_record_for_session(sessions, index, session_id)
            phase = _phase_of(rec)
            gate = evaluate_tool_gate(
                tool_name="lh_teach_question",
                phase=phase,
                has_tree=rec is not None and rec.tree is not None,
                turn_gate=rec.hermes.turn_gate if rec and rec.hermes else None,
            )
            if not gate.allowed or not chat_id or rec is None or rec.tree is None:
                return _json_response(
                    {"ok": False, "error": gate.block_message or "No active lesson."}
                )

            raw_node_id = (args or {}).get("node_id") or (args or {}).get("nodeId") or ""
            valid_ids = [n.id for n in rec.tree.nodes]
            node_decision = validate_teach_node_id(raw_node_id, valid_ids)
            if not node_decision.allowed:
                return _json_response(
                    {
                        "ok": False,
                        "error": node_decision.block_message,
                        "valid_node_ids": valid_ids,
                    }
                )
            node_id = str(raw_node_id).strip()

            q_type = str((args or {}).get("question_type") or "").strip().lower()
            if q_type not in ("predict", "check"):
                return _json_response(
                    {
                        "ok": False,
                        "error": "question_type must be 'predict' or 'check'.",
                    }
                )

            question = str((args or {}).get("question") or "").strip()
            committed = str((args or {}).get("committed_answer") or "").strip()
            if not question or not committed:
                return _json_response(
                    {
                        "ok": False,
                        "error": "lh_teach_question requires non-empty `question` and `committed_answer`.",
                    }
                )

            raw_signals = (args or {}).get("misconception_signals") or []
            signals = (
                [str(s).strip() for s in raw_signals if str(s).strip()]
                if isinstance(raw_signals, list)
                else []
            )
            pending = {
                "kind": "teach",
                "node_id": node_id,
                "question_type": q_type,
                "question": question,
                "committed_answer": committed,
                "misconception_signals": signals,
            }

            def _record_teach(cur: ChatRecord) -> ChatRecord:
                meta = cur.hermes or HermesSessionMeta()
                updated = HermesSessionMeta(
                    schema_version=meta.schema_version,
                    status=meta.status,
                    phase="teach",
                    turn_gate="awaiting_teach_answer",
                    last_platform=meta.last_platform,
                    conversation_ids=meta.conversation_ids,
                    source=meta.source,
                    probe_summary=meta.probe_summary,
                    pending_question=pending,
                    extra=meta.extra,
                )
                return _with_hermes_meta(cur, updated)

            sessions.update_session(chat_id, _record_teach)
            return _json_response(
                {
                    "ok": True,
                    "chat_id": chat_id,
                    "phase": "teach",
                    "node_id": node_id,
                    "question_type": q_type,
                    "turn_gate": "awaiting_teach_answer",
                }
            )
        except Exception as exc:
            return _json_response({"ok": False, "error": str(exc)})

    return {
        "lh_start_session": lh_start_session,
        "lh_resume_session": lh_resume_session,
        "lh_pause_session": lh_pause_session,
        "lh_complete_session": lh_complete_session,
        "lh_graph_lookup": lh_graph_lookup,
        "lh_probe_question": lh_probe_question,
        "lh_probe_done": lh_probe_done,
        "lh_plan_init": lh_plan_init,
        "lh_teach_question": lh_teach_question,
    }
