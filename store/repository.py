"""Filesystem repositories for LearnHarness v1 sessions, graph ledgers, and Hermes index."""

from __future__ import annotations

import re
import secrets
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .errors import CorruptDataError, UnsupportedFormatVersionError
from .io import (
    atomic_json_write,
    atomic_jsonl_write,
    file_lock,
    locked_jsonl_append,
    read_json_file,
    read_jsonl_file,
    safe_path,
    validate_record_id,
)
from .models import (
    ChatRecord,
    CoverageEntry,
    GraphChain,
    GraphNode,
    HermesSessionMeta,
    PlanTree,
    SessionCheckpoint,
)

CHAT_ID_RE = re.compile(r"^chat_[a-f0-9]{12}$")


def new_chat_id() -> str:
    return f"chat_{secrets.token_hex(6)}"


def new_message_id() -> str:
    return f"msg_{secrets.token_hex(6)}"


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _validate_format_version(version: Any, *, source: str) -> int:
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise UnsupportedFormatVersionError(
            f"{source} has invalid format version {version!r}; only version 1 is supported."
        )
    if version > 1:
        raise UnsupportedFormatVersionError(
            f"{source} uses format version {version}; this plugin supports version 1 only."
        )
    return version


class SessionStore:
    """Durable LearnHarness v1 chat record store under `<data_dir>/chats/`."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir.resolve()
        self.chats_dir = self.data_dir / "chats"

    def _chat_path(self, chat_id: str) -> Path:
        validate_record_id(chat_id, pattern=CHAT_ID_RE, label="chat_id")
        return safe_path(self.data_dir, Path("chats") / f"{chat_id}.json")

    def _lock_path(self, chat_id: str) -> Path:
        validate_record_id(chat_id, pattern=CHAT_ID_RE, label="chat_id")
        return safe_path(self.data_dir, Path("chats") / f".{chat_id}.lock")

    def _read_raw_checked(self, chat_id: str, path: Path) -> dict[str, Any]:
        raw = read_json_file(path, missing=None)
        if raw is None:
            raise FileNotFoundError(f"Chat session not found: {chat_id}")
        if not isinstance(raw, dict):
            raise CorruptDataError(f"Chat record {chat_id} is not a JSON object.")
        _validate_format_version(raw.get("version", 1), source=f"chats/{chat_id}.json")
        if raw.get("id") != chat_id:
            raise CorruptDataError(f"Chat record ID mismatch in {path.name}: {raw.get('id')!r}")
        if not all(isinstance(raw.get(k), str) for k in ("title", "createdAt", "updatedAt")):
            raise CorruptDataError(f"Chat record {chat_id} is missing string title/date fields.")
        if not isinstance(raw.get("messages"), list):
            raise CorruptDataError(f"Chat record {chat_id} is missing messages list.")
        return raw

    def create_session(
        self,
        title: str,
        *,
        kind: str = "teach",
        hermes: HermesSessionMeta | None = None,
        tree: PlanTree | None = None,
        messages: Sequence[dict[str, Any]] = (),
        chat_id: str | None = None,
        now_iso: str | None = None,
    ) -> ChatRecord:
        cid = chat_id or new_chat_id()
        now = now_iso or _utc_now_iso()
        record = ChatRecord(
            id=cid,
            title=title,
            created_at=now,
            updated_at=now,
            messages=tuple(dict(m) for m in messages),
            version=1,
            kind=kind,
            tree=tree,
            extractions=(),
            hermes=hermes,
        )
        return self.save_session(record)

    def get_session(self, chat_id: str) -> ChatRecord:
        path = self._chat_path(chat_id)
        raw = self._read_raw_checked(chat_id, path)
        return ChatRecord.from_dict(raw)

    def save_session(self, record: ChatRecord) -> ChatRecord:
        _validate_format_version(record.version, source=f"ChatRecord({record.id})")
        path = self._chat_path(record.id)
        lock_path = self._lock_path(record.id)
        with file_lock(lock_path):
            merged_extra = dict(record.extra)
            if path.exists():
                existing = self._read_raw_checked(record.id, path)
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
                disk_extra = {k: v for k, v in existing.items() if k not in known}
                disk_extra.update(merged_extra)
                merged_extra = disk_extra
            to_save = ChatRecord(
                id=record.id,
                title=record.title,
                created_at=record.created_at,
                updated_at=record.updated_at,
                messages=record.messages,
                version=1,
                kind=record.kind,
                tree=record.tree,
                extractions=record.extractions,
                hermes=record.hermes,
                extra=merged_extra,
            )
            atomic_json_write(path, to_save.to_dict())
            return to_save

    def update_session(
        self,
        chat_id: str,
        updater: Callable[[ChatRecord], ChatRecord],
    ) -> ChatRecord:
        path = self._chat_path(chat_id)
        lock_path = self._lock_path(chat_id)
        with file_lock(lock_path):
            current = ChatRecord.from_dict(self._read_raw_checked(chat_id, path))
            updated = updater(current)
            _validate_format_version(updated.version, source=f"ChatRecord({chat_id})")
            if updated.id != chat_id:
                raise CorruptDataError(
                    f"Updater cannot change chat_id {chat_id!r} to {updated.id!r}"
                )
            merged_extra = dict(current.extra)
            merged_extra.update(updated.extra)
            final = ChatRecord(
                id=updated.id,
                title=updated.title,
                created_at=updated.created_at,
                updated_at=updated.updated_at,
                messages=updated.messages,
                version=1,
                kind=updated.kind,
                tree=updated.tree,
                extractions=updated.extractions,
                hermes=updated.hermes,
                extra=merged_extra,
            )
            atomic_json_write(path, final.to_dict())
            return final

    def append_messages(
        self,
        chat_id: str,
        new_messages: Sequence[dict[str, Any]],
        *,
        updated_at: str | None = None,
    ) -> ChatRecord:
        now = updated_at or _utc_now_iso()

        def _append(record: ChatRecord) -> ChatRecord:
            return ChatRecord(
                id=record.id,
                title=record.title,
                created_at=record.created_at,
                updated_at=now,
                messages=(*record.messages, *(dict(m) for m in new_messages)),
                version=record.version,
                kind=record.kind,
                tree=record.tree,
                extractions=record.extractions,
                hermes=record.hermes,
                extra=record.extra,
            )

        return self.update_session(chat_id, _append)

    def list_chat_records(self) -> list[ChatRecord]:
        if not self.chats_dir.is_dir():
            return []
        records: list[ChatRecord] = []
        for path in sorted(self.chats_dir.glob("chat_*.json")):
            chat_id = path.stem
            if not CHAT_ID_RE.fullmatch(chat_id):
                continue
            try:
                records.append(self.get_session(chat_id))
            except (CorruptDataError, UnsupportedFormatVersionError, FileNotFoundError):
                continue
        records.sort(key=lambda rec: rec.updated_at, reverse=True)
        return records


class GraphStore:
    """Durable LearnHarness v1 graph ledger store under `<data_dir>/graph/`."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir.resolve()
        self.graph_dir = self.data_dir / "graph"
        self.format_path = safe_path(self.data_dir, "graph/format.json")
        self.nodes_path = safe_path(self.data_dir, "graph/nodes.jsonl")
        self.chains_path = safe_path(self.data_dir, "graph/chains.jsonl")
        self.coverage_path = safe_path(self.data_dir, "graph/coverage.jsonl")
        self.sessions_path = safe_path(self.data_dir, "graph/sessions.jsonl")
        self.lock_path = safe_path(self.data_dir, "graph/.graph.lock")

    @contextmanager
    def lock(self) -> Iterator[None]:
        with file_lock(self.lock_path):
            yield

    def _check_format_if_exists(self) -> None:
        stamp = read_json_file(self.format_path, missing=None)
        if stamp is None:
            return
        if not isinstance(stamp, dict):
            raise UnsupportedFormatVersionError("graph/format.json must be a JSON object.")
        _validate_format_version(stamp.get("version"), source="graph/format.json")

    def ensure_format_stamp(self) -> None:
        stamp = read_json_file(self.format_path, missing=None)
        if stamp is None:
            atomic_json_write(self.format_path, {"version": 1}, indent=2)
            return
        if not isinstance(stamp, dict):
            raise UnsupportedFormatVersionError("graph/format.json must be a JSON object.")
        _validate_format_version(stamp.get("version"), source="graph/format.json")

    def read_nodes(self) -> list[GraphNode]:
        self._check_format_if_exists()
        return [GraphNode.from_dict(item) for item in read_jsonl_file(self.nodes_path)]

    def read_chains(self) -> list[GraphChain]:
        self._check_format_if_exists()
        return [GraphChain.from_dict(item) for item in read_jsonl_file(self.chains_path)]

    def read_coverage(self) -> list[CoverageEntry]:
        self._check_format_if_exists()
        return [CoverageEntry.from_dict(item) for item in read_jsonl_file(self.coverage_path)]

    def read_checkpoints(self) -> list[SessionCheckpoint]:
        self._check_format_if_exists()
        return [SessionCheckpoint.from_dict(item) for item in read_jsonl_file(self.sessions_path)]

    def append_node(self, node: GraphNode) -> None:
        self.ensure_format_stamp()
        locked_jsonl_append(self.nodes_path, self.lock_path, [node.to_dict()])

    def append_chain(self, chain: GraphChain) -> None:
        self.ensure_format_stamp()
        locked_jsonl_append(self.chains_path, self.lock_path, [chain.to_dict()])

    def rewrite_chains(self, chains: Sequence[GraphChain]) -> None:
        self.ensure_format_stamp()
        with self.lock():
            atomic_jsonl_write(self.chains_path, [c.to_dict() for c in chains])

    def append_coverage(self, entry: CoverageEntry) -> None:
        self.ensure_format_stamp()
        locked_jsonl_append(self.coverage_path, self.lock_path, [entry.to_dict()])

    def append_checkpoint(self, checkpoint: SessionCheckpoint) -> None:
        self.ensure_format_stamp()
        locked_jsonl_append(self.sessions_path, self.lock_path, [checkpoint.to_dict()])


class IndexStore:
    """Fast O(1) Hermes lookup index with self-healing reconciliation against SessionStore."""

    def __init__(self, data_dir: Path, session_store: SessionStore | None = None) -> None:
        self.data_dir = data_dir.resolve()
        self.session_store = session_store or SessionStore(self.data_dir)
        self.index_path = safe_path(self.data_dir, "hermes-index.json")
        self.lock_path = safe_path(self.data_dir, ".hermes-index.lock")

    @staticmethod
    def _empty_index() -> dict[str, Any]:
        return {
            "schemaVersion": 1,
            "activeByConversation": {},
            "lastActiveChatId": None,
            "pendingBySender": {},
        }

    def _chat_exists(self, chat_id: str) -> bool:
        if not CHAT_ID_RE.fullmatch(chat_id):
            return False
        path = self.session_store.chats_dir / f"{chat_id}.json"
        return path.is_file()

    def rebuild_from_sessions(self, session_store: SessionStore | None = None) -> dict[str, Any]:
        store = session_store or self.session_store
        rebuilt = self._empty_index()
        records = store.list_chat_records()
        for rec in records:
            if rec.hermes is None:
                continue
            if rec.hermes.status in ("active", "paused") and rebuilt["lastActiveChatId"] is None:
                rebuilt["lastActiveChatId"] = rec.id
            if rec.hermes.status == "active":
                for conv_id in rec.hermes.conversation_ids:
                    if conv_id not in rebuilt["activeByConversation"]:
                        rebuilt["activeByConversation"][conv_id] = rec.id
        return rebuilt

    def _load_unlocked(self) -> dict[str, Any]:
        try:
            raw = read_json_file(self.index_path, missing=None)
        except CorruptDataError:
            raw = None

        if not isinstance(raw, dict) or raw.get("schemaVersion") != 1:
            rebuilt = self.rebuild_from_sessions()
            atomic_json_write(self.index_path, rebuilt)
            return rebuilt

        active = raw.get("activeByConversation")
        pending = raw.get("pendingBySender")
        last_active = raw.get("lastActiveChatId")
        if not isinstance(active, dict) or not isinstance(pending, dict):
            rebuilt = self.rebuild_from_sessions()
            atomic_json_write(self.index_path, rebuilt)
            return rebuilt

        cleaned_active = {
            str(k): str(v) for k, v in active.items() if isinstance(v, str) and self._chat_exists(v)
        }
        cleaned_pending = {
            str(k): str(v)
            for k, v in pending.items()
            if isinstance(v, str) and self._chat_exists(v)
        }
        cleaned_last = (
            last_active if isinstance(last_active, str) and self._chat_exists(last_active) else None
        )
        dirty = (
            len(cleaned_active) != len(active)
            or len(cleaned_pending) != len(pending)
            or cleaned_last != last_active
        )
        data = {
            "schemaVersion": 1,
            "activeByConversation": cleaned_active,
            "lastActiveChatId": cleaned_last,
            "pendingBySender": cleaned_pending,
        }
        if dirty:
            atomic_json_write(self.index_path, data)
        return data

    def bind_conversation(self, conversation_id: str, chat_id: str) -> None:
        with file_lock(self.lock_path):
            data = self._load_unlocked()
            data["activeByConversation"][conversation_id] = chat_id
            data["lastActiveChatId"] = chat_id
            atomic_json_write(self.index_path, data)

    def unbind_conversation(self, conversation_id: str) -> None:
        with file_lock(self.lock_path):
            data = self._load_unlocked()
            data["activeByConversation"].pop(conversation_id, None)
            atomic_json_write(self.index_path, data)

    def rebind_conversation(self, old_conversation_id: str, new_conversation_id: str) -> str | None:
        with file_lock(self.lock_path):
            data = self._load_unlocked()
            chat_id = data["activeByConversation"].pop(old_conversation_id, None)
            if isinstance(chat_id, str) and self._chat_exists(chat_id):
                data["activeByConversation"][new_conversation_id] = chat_id
                atomic_json_write(self.index_path, data)
                return chat_id
            atomic_json_write(self.index_path, data)
            return None

    def get_active_chat_id(self, conversation_id: str) -> str | None:
        with file_lock(self.lock_path):
            data = self._load_unlocked()
            chat_id = data["activeByConversation"].get(conversation_id)
            return chat_id if isinstance(chat_id, str) else None

    def set_last_active(self, chat_id: str | None) -> None:
        with file_lock(self.lock_path):
            data = self._load_unlocked()
            data["lastActiveChatId"] = chat_id
            atomic_json_write(self.index_path, data)

    def get_last_active_chat_id(self) -> str | None:
        with file_lock(self.lock_path):
            data = self._load_unlocked()
            chat_id = data.get("lastActiveChatId")
            return chat_id if isinstance(chat_id, str) else None

    @staticmethod
    def _sender_key(platform: str, sender_id: str) -> str:
        return f"{platform}:{sender_id}"

    def set_pending_sender(self, platform: str, sender_id: str, chat_id: str) -> None:
        with file_lock(self.lock_path):
            data = self._load_unlocked()
            data["pendingBySender"][self._sender_key(platform, sender_id)] = chat_id
            data["lastActiveChatId"] = chat_id
            atomic_json_write(self.index_path, data)

    def pop_pending_sender(self, platform: str, sender_id: str) -> str | None:
        with file_lock(self.lock_path):
            data = self._load_unlocked()
            chat_id = data["pendingBySender"].pop(self._sender_key(platform, sender_id), None)
            atomic_json_write(self.index_path, data)
            return chat_id if isinstance(chat_id, str) else None
