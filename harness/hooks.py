"""Seven Hermes lifecycle hooks and LearnHarness v1 transcript recording."""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable, Mapping
from contextlib import suppress
from datetime import UTC, datetime
from typing import Any, Protocol

if __package__ and "." in __package__:
    from ..store.graph import find_propositions
    from ..store.models import ChatRecord, HermesSessionMeta
    from ..store.repository import GraphStore, IndexStore, SessionStore, new_message_id
    from .prompts import MAX_STATE_CHARS, render_turn_state
    from .state_machine import Phase, evaluate_tool_gate, validate_teach_node_id
    from .tools import resolve_session_id
else:
    from harness.prompts import MAX_STATE_CHARS, render_turn_state
    from harness.state_machine import Phase, evaluate_tool_gate, validate_teach_node_id
    from harness.tools import resolve_session_id
    from store.graph import find_propositions
    from store.models import ChatRecord, HermesSessionMeta
    from store.repository import GraphStore, IndexStore, SessionStore, new_message_id

logger = logging.getLogger(__name__)

_LOCAL_PLATFORMS = frozenset({"", "cli", "tui", "desktop"})
_TEACH_TURN_EXEMPT_TOOLS = frozenset(
    {"lh_teach_question", "lh_pause_session", "lh_complete_session", "lh_plan_init"}
)


class HookRuntimePort(Protocol):
    """Runtime services required by LearnHarness lifecycle hooks."""

    def get_stores(self) -> tuple[SessionStore, GraphStore, IndexStore]: ...

    def trigger_extraction(self, chat_id: str) -> bool: ...

    def redact_text(self, text: str, *, force: bool = False) -> str: ...


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _now_ms() -> int:
    return int(time.time() * 1000)


def extract_sender_id(
    source: Any = None,
    session_key: str = "",
    sender_id: str = "",
) -> str:
    """Resolve a stable sender identifier without crossing gateway users."""
    if isinstance(sender_id, str) and sender_id.strip():
        return sender_id.strip()
    if source is not None:
        for attr in ("user_id", "chat_id"):
            val = source.get(attr) if isinstance(source, Mapping) else getattr(source, attr, None)
            if isinstance(val, str) and val.strip():
                return val.strip()
    if isinstance(session_key, str) and session_key.strip():
        return session_key.strip()
    return "local"


def _flatten_user_message(user_message: Any) -> str:
    if isinstance(user_message, str):
        return user_message
    if isinstance(user_message, list):
        parts: list[str] = []
        for item in user_message:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping) and item.get("type") == "text":
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(p for p in parts if p)
    return "" if user_message is None else str(user_message)


def _with_meta(
    record: ChatRecord,
    hermes: HermesSessionMeta,
    *,
    messages: tuple[dict[str, Any], ...] | None = None,
) -> ChatRecord:
    return ChatRecord(
        id=record.id,
        title=record.title,
        created_at=record.created_at,
        updated_at=_utc_now_iso(),
        messages=record.messages if messages is None else messages,
        version=record.version,
        kind=record.kind,
        tree=record.tree,
        extractions=record.extractions,
        hermes=hermes,
        extra=record.extra,
    )


def _parse_tool_error(result: Any, status: str | None) -> bool:
    if status == "error":
        return True
    if not isinstance(result, str) or not result.strip():
        return False
    try:
        parsed = json.loads(result)
    except ValueError:
        return False
    if not isinstance(parsed, dict):
        return False
    if parsed.get("ok") is False:
        return True
    return "error" in parsed or "errors" in parsed


class LearnHarnessHooks:
    """Implements all 7 Hermes lifecycle hooks for LearnHarness."""

    def __init__(self, runtime: HookRuntimePort) -> None:
        self.runtime = runtime
        self._lock = threading.Lock()
        self._turn_tools: dict[tuple[str, str], list[dict[str, Any]]] = {}
        self._turn_chats: dict[tuple[str, str], str] = {}

    def _safe_redact(self, text: str) -> str:
        try:
            return self.runtime.redact_text(text, force=False)
        except Exception:
            return text

    def _promote_pending_sender(
        self,
        sessions: SessionStore,
        index: IndexStore,
        session_id: str,
        platform: str,
        sender_id: str,
    ) -> str | None:
        if not session_id:
            return None
        plat = (platform or "").strip().lower()
        sid_key = (sender_id or "").strip() or "local"
        chat_id = index.pop_pending_sender(plat, sid_key)
        if chat_id is None and plat in _LOCAL_PLATFORMS:
            for fallback_plat in (plat or "cli", "cli", ""):
                chat_id = index.pop_pending_sender(fallback_plat, "local")
                if chat_id is not None:
                    break
        if chat_id is None:
            return None

        try:

            def _bind(rec: ChatRecord) -> ChatRecord:
                meta = rec.hermes or HermesSessionMeta()
                convs = list(meta.conversation_ids)
                if session_id not in convs:
                    convs.append(session_id)
                updated = HermesSessionMeta(
                    schema_version=meta.schema_version,
                    status="active",
                    phase=meta.phase,
                    turn_gate=meta.turn_gate,
                    last_platform=plat or meta.last_platform,
                    conversation_ids=tuple(convs),
                    source=meta.source,
                    probe_summary=meta.probe_summary,
                    pending_question=meta.pending_question,
                    extra=meta.extra,
                )
                return _with_meta(rec, updated)

            sessions.update_session(chat_id, _bind)
        except FileNotFoundError:
            return None

        index.bind_conversation(session_id, chat_id)
        return chat_id

    def pre_llm_call(
        self,
        session_id: str = "",
        user_message: Any = "",
        platform: str = "",
        sender_id: str = "",
        turn_id: str = "",
        task_id: str = "",
        conversation_id: str = "",
        **kwargs: Any,
    ) -> dict[str, str] | None:
        """Record redacted learner message, clear turn gate, and inject bounded state."""
        del kwargs
        try:
            sid = resolve_session_id(
                {
                    "session_id": session_id,
                    "task_id": task_id,
                    "conversation_id": conversation_id,
                }
            )
            if not sid:
                return None

            sessions, graph_store, index = self.runtime.get_stores()
            chat_id = index.get_active_chat_id(sid)
            if chat_id is None:
                chat_id = self._promote_pending_sender(
                    sessions, index, sid, platform, sender_id
                )
            if chat_id is None:
                return None

            try:
                record = sessions.get_session(chat_id)
            except FileNotFoundError:
                index.unbind_conversation(sid)
                return None

            if record.hermes is None or record.hermes.status != "active":
                return None

            prior_pending = record.hermes.pending_question
            missed_nudge = bool(record.hermes.extra.get("missedTeachQuestion", False))
            plat = (platform or "").strip() or None
            user_text = _flatten_user_message(user_message)
            redacted_user = self._safe_redact(user_text) if user_text else ""

            def _on_user_turn(cur: ChatRecord) -> ChatRecord:
                meta = cur.hermes or HermesSessionMeta()
                extra = dict(meta.extra)
                extra["missedTeachQuestion"] = False
                new_msgs = list(cur.messages)
                if redacted_user:
                    new_msgs.append(
                        {
                            "id": new_message_id(),
                            "role": "user",
                            "content": redacted_user,
                            "timestamp": _now_ms(),
                        }
                    )
                updated_meta = HermesSessionMeta(
                    schema_version=meta.schema_version,
                    status=meta.status,
                    phase=meta.phase,
                    turn_gate=None,
                    last_platform=plat or meta.last_platform,
                    conversation_ids=meta.conversation_ids,
                    source=meta.source,
                    probe_summary=meta.probe_summary,
                    pending_question=None,
                    extra=extra,
                )
                return _with_meta(cur, updated_meta, messages=tuple(new_msgs))

            updated_record = sessions.update_session(chat_id, _on_user_turn)

            turn_key = (sid, str(turn_id or ""))
            with self._lock:
                self._turn_chats[turn_key] = chat_id
                self._turn_tools[turn_key] = []

            phase = updated_record.hermes.phase if updated_record.hermes else "probe"
            graph_hits = (
                find_propositions(graph_store, updated_record.title, limit=6)
                if phase in ("probe", "plan")
                else []
            )
            source_excerpt = (
                updated_record.hermes.source.brief
                if updated_record.hermes and updated_record.hermes.source
                else ""
            )

            rendered = render_turn_state(
                updated_record,
                graph_hits=graph_hits,
                source_excerpt=source_excerpt,
                pending_question=prior_pending,
                missed_question_nudge=missed_nudge,
                max_chars=MAX_STATE_CHARS,
            )
            return {"context": rendered}
        except Exception as exc:
            logger.warning("LearnHarness pre_llm_call failed (fail-open): %s", exc)
            return None

    def pre_tool_call(
        self,
        tool_name: str = "",
        args: dict[str, Any] | None = None,
        session_id: str = "",
        task_id: str = "",
        conversation_id: str = "",
        **kwargs: Any,
    ) -> dict[str, str] | None:
        """Enforce phase gates strictly on lh_* tools; always fail open for other Hermes tools."""
        del kwargs
        if not isinstance(tool_name, str) or not tool_name.startswith("lh_"):
            return None

        try:
            sid = resolve_session_id(
                {
                    "session_id": session_id,
                    "task_id": task_id,
                    "conversation_id": conversation_id,
                }
            )
            sessions, _, index = self.runtime.get_stores()
            record: ChatRecord | None = None
            phase: Phase | None = None
            if sid:
                chat_id = index.get_active_chat_id(sid)
                if chat_id:
                    try:
                        candidate = sessions.get_session(chat_id)
                        if candidate.hermes is not None and candidate.hermes.status == "active":
                            record = candidate
                            p = candidate.hermes.phase
                            if p in ("probe", "plan", "teach"):
                                phase = p  # type: ignore[assignment]
                    except FileNotFoundError:
                        record = None

            decision = evaluate_tool_gate(
                tool_name=tool_name,
                phase=phase,
                has_tree=record is not None and record.tree is not None,
                turn_gate=record.hermes.turn_gate if record and record.hermes else None,
            )
            if not decision.allowed:
                return {
                    "action": "block",
                    "message": decision.block_message or f"Blocked {tool_name}.",
                }

            if tool_name == "lh_teach_question" and record is not None and record.tree is not None:
                raw_node = (args or {}).get("node_id") or (args or {}).get("nodeId") or ""
                node_decision = validate_teach_node_id(
                    raw_node, [n.id for n in record.tree.nodes]
                )
                if not node_decision.allowed:
                    return {
                        "action": "block",
                        "message": node_decision.block_message or "Invalid node_id.",
                    }

            return None
        except Exception as exc:
            return {
                "action": "block",
                "message": f"LearnHarness policy gate error for {tool_name}: {exc}",
            }

    def post_tool_call(
        self,
        tool_name: str = "",
        args: dict[str, Any] | None = None,
        result: Any = "",
        session_id: str = "",
        task_id: str = "",
        conversation_id: str = "",
        turn_id: str = "",
        tool_call_id: str = "",
        status: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Buffer lh_* tool calls for the active turn so post_llm_call writes v1 blocks."""
        del kwargs
        if not isinstance(tool_name, str) or not tool_name.startswith("lh_"):
            return
        try:
            sid = resolve_session_id(
                {
                    "session_id": session_id,
                    "task_id": task_id,
                    "conversation_id": conversation_id,
                }
            )
            if not sid:
                return

            turn_key = (sid, str(turn_id or ""))
            is_error = _parse_tool_error(result, status)
            result_str = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)

            started_chat_id: str | None = None
            if tool_name in ("lh_start_session", "lh_resume_session") and not is_error:
                try:
                    parsed = json.loads(result_str)
                    if isinstance(parsed, dict) and parsed.get("ok") is True:
                        cid = parsed.get("chat_id")
                        if isinstance(cid, str) and cid:
                            started_chat_id = cid
                except ValueError:
                    pass

            entry = {
                "tool_name": tool_name,
                "tool_call_id": str(tool_call_id or new_message_id()),
                "args": dict(args or {}),
                "result": result_str,
                "is_error": is_error,
            }
            with self._lock:
                if started_chat_id is not None:
                    self._turn_chats[turn_key] = started_chat_id
                self._turn_tools.setdefault(turn_key, []).append(entry)
        except Exception as exc:
            logger.debug("LearnHarness post_tool_call failed (non-fatal): %s", exc)

    def post_llm_call(
        self,
        session_id: str = "",
        task_id: str = "",
        conversation_id: str = "",
        turn_id: str = "",
        assistant_response: str = "",
        **kwargs: Any,
    ) -> None:
        """Persist native LearnHarness v1 assistant + toolCall + toolResult rows atomically."""
        del kwargs
        try:
            sid = resolve_session_id(
                {
                    "session_id": session_id,
                    "task_id": task_id,
                    "conversation_id": conversation_id,
                }
            )
            if not sid:
                return

            turn_key = (sid, str(turn_id or ""))
            with self._lock:
                buffered_tools = self._turn_tools.pop(turn_key, [])
                chat_id = self._turn_chats.pop(turn_key, None)

            sessions, _, index = self.runtime.get_stores()
            if not chat_id:
                chat_id = index.get_active_chat_id(sid)
            if not chat_id:
                return

            now_ms = _now_ms()
            redacted_assistant = (
                self._safe_redact(assistant_response) if isinstance(assistant_response, str) else ""
            )

            content_blocks: list[dict[str, Any]] = []
            if redacted_assistant:
                content_blocks.append({"type": "text", "text": redacted_assistant})
            for tool in buffered_tools:
                content_blocks.append(
                    {
                        "type": "toolCall",
                        "id": tool["tool_call_id"],
                        "name": tool["tool_name"],
                        "arguments": tool["args"],
                    }
                )

            new_rows: list[dict[str, Any]] = []
            if content_blocks:
                new_rows.append(
                    {
                        "id": new_message_id(),
                        "role": "assistant",
                        "content": content_blocks,
                        "timestamp": now_ms,
                    }
                )
            for tool in buffered_tools:
                new_rows.append(
                    {
                        "id": new_message_id(),
                        "role": "toolResult",
                        "toolCallId": tool["tool_call_id"],
                        "toolName": tool["tool_name"],
                        "content": [{"type": "text", "text": self._safe_redact(tool["result"])}],
                        "isError": bool(tool["is_error"]),
                        "timestamp": now_ms,
                    }
                )

            had_teach_action = any(
                (not t["is_error"]) and t["tool_name"] in _TEACH_TURN_EXEMPT_TOOLS
                for t in buffered_tools
            )

            def _append_turn(cur: ChatRecord) -> ChatRecord:
                meta = cur.hermes or HermesSessionMeta()
                extra = dict(meta.extra)
                if meta.status == "active" and meta.phase == "teach":
                    extra["missedTeachQuestion"] = not had_teach_action
                else:
                    extra["missedTeachQuestion"] = False
                updated_meta = HermesSessionMeta(
                    schema_version=meta.schema_version,
                    status=meta.status,
                    phase=meta.phase,
                    turn_gate=meta.turn_gate,
                    last_platform=meta.last_platform,
                    conversation_ids=meta.conversation_ids,
                    source=meta.source,
                    probe_summary=meta.probe_summary,
                    pending_question=meta.pending_question,
                    extra=extra,
                )
                return _with_meta(
                    cur,
                    updated_meta,
                    messages=(*cur.messages, *new_rows),
                )

            try:
                sessions.update_session(chat_id, _append_turn)
            except FileNotFoundError:
                return
        except Exception as exc:
            logger.warning("LearnHarness post_llm_call failed (non-fatal): %s", exc)

    def post_compaction(
        self,
        session_id: str = "",
        old_session_id: str = "",
        **kwargs: Any,
    ) -> None:
        """Rebind active LearnHarness lesson across rotated compaction sessions."""
        del kwargs
        try:
            if not old_session_id or not session_id or old_session_id == session_id:
                return
            sessions, _, index = self.runtime.get_stores()
            chat_id = index.rebind_conversation(old_session_id, session_id)
            if not chat_id:
                return

            def _add_conv(cur: ChatRecord) -> ChatRecord:
                meta = cur.hermes or HermesSessionMeta()
                convs = list(meta.conversation_ids)
                if session_id not in convs:
                    convs.append(session_id)
                updated = HermesSessionMeta(
                    schema_version=meta.schema_version,
                    status=meta.status,
                    phase=meta.phase,
                    turn_gate=meta.turn_gate,
                    last_platform=meta.last_platform,
                    conversation_ids=tuple(convs),
                    source=meta.source,
                    probe_summary=meta.probe_summary,
                    pending_question=meta.pending_question,
                    extra=meta.extra,
                )
                return _with_meta(cur, updated)

            sessions.update_session(chat_id, _add_conv)
        except Exception as exc:
            logger.warning("LearnHarness post_compaction failed (non-fatal): %s", exc)

    def _finalize_or_reset(self, session_id: str) -> None:
        try:
            if not session_id:
                return
            sessions, _, index = self.runtime.get_stores()
            chat_id = index.get_active_chat_id(session_id)
            if not chat_id:
                return

            def _pause_if_active(cur: ChatRecord) -> ChatRecord:
                meta = cur.hermes or HermesSessionMeta()
                if meta.status != "active":
                    return cur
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
                return _with_meta(cur, updated)

            with suppress(FileNotFoundError):
                sessions.update_session(chat_id, _pause_if_active)
            index.unbind_conversation(session_id)
            index.set_last_active(chat_id)
            with suppress(Exception):
                self.runtime.trigger_extraction(chat_id)
        except Exception as exc:
            logger.warning("LearnHarness finalize/reset failed (non-fatal): %s", exc)

    def on_session_finalize(self, session_id: str = "", **kwargs: Any) -> None:
        del kwargs
        self._finalize_or_reset(session_id)

    def on_session_reset(self, session_id: str = "", **kwargs: Any) -> None:
        del kwargs
        self._finalize_or_reset(session_id)

    def hooks_map(self) -> dict[str, Callable[..., Any]]:
        """Return exact 7 hook callbacks keyed by Hermes hook name."""
        return {
            "pre_llm_call": self.pre_llm_call,
            "pre_tool_call": self.pre_tool_call,
            "post_tool_call": self.post_tool_call,
            "post_llm_call": self.post_llm_call,
            "post_compaction": self.post_compaction,
            "on_session_finalize": self.on_session_finalize,
            "on_session_reset": self.on_session_reset,
        }
