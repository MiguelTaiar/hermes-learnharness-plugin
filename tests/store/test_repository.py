"""Tests for SessionStore, GraphStore, and IndexStore."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from store import (
    ChatRecord,
    CoverageEntry,
    GraphChain,
    GraphNode,
    GraphStore,
    HermesSessionMeta,
    IndexStore,
    ProvenancePoint,
    SessionCheckpoint,
    SessionStore,
    UnsupportedFormatVersionError,
    parse_and_create_tree,
)


def test_session_store_crud_preserves_unknown_fields_and_refuses_v2(data_dir: Path) -> None:
    sessions = SessionStore(data_dir)
    tree = parse_and_create_tree("graph TD\na[Alpha] --> b[Beta]")
    meta = HermesSessionMeta(status="active", phase="teach", conversation_ids=("conv_1",))
    created = sessions.create_session(
        "Intro to Graphs",
        hermes=meta,
        tree=tree,
        messages=[{"id": "msg_1", "role": "user", "content": "Hi", "timestamp": 1000}],
    )

    chat_file = data_dir / "chats" / f"{created.id}.json"
    raw = json.loads(chat_file.read_text(encoding="utf-8"))
    raw["sideChats"] = [{"id": "sc_1", "title": "Side note"}]
    raw["settings"] = {"theme": "dark"}
    chat_file.write_text(json.dumps(raw), encoding="utf-8")

    updated = sessions.append_messages(
        created.id,
        [
            {
                "id": "msg_2",
                "role": "assistant",
                "content": [{"type": "text", "text": "Hello!"}],
                "timestamp": 2000,
            }
        ],
    )
    assert len(updated.messages) == 2

    reloaded_raw = json.loads(chat_file.read_text(encoding="utf-8"))
    assert reloaded_raw["sideChats"] == [{"id": "sc_1", "title": "Side note"}]
    assert reloaded_raw["settings"] == {"theme": "dark"}

    # Version > 1 must raise UnsupportedFormatVersionError and never be overwritten
    reloaded_raw["version"] = 2
    chat_file.write_text(json.dumps(reloaded_raw), encoding="utf-8")
    with pytest.raises(UnsupportedFormatVersionError):
        sessions.get_session(created.id)
    with pytest.raises(UnsupportedFormatVersionError):
        sessions.save_session(ChatRecord.from_dict({**reloaded_raw, "version": 1}))
    assert json.loads(chat_file.read_text(encoding="utf-8"))["version"] == 2


def test_graph_store_format_stamp_roundtrip_and_v2_refusal(data_dir: Path) -> None:
    graph_store = GraphStore(data_dir)
    node = GraphNode(
        "n_1234567890ab",
        "Node",
        "Stmt",
        ("alias",),
        "2026-11-22T00:00:00Z",
        (ProvenancePoint("chat_1", "m1"),),
    )
    chain = GraphChain(
        "arg_1234567890ab",
        ("n_1234567890ab",),
        "n_abcdef123456",
        "2026-11-22T00:00:00Z",
        (ProvenancePoint("chat_1", ""),),
    )
    cov = CoverageEntry("chat_1", "m1", "fp_1", 10, "2026-11-22T00:00:00Z")
    chk = SessionCheckpoint("chat_1", "2026-11-22T00:00:00Z")

    graph_store.append_node(node)
    graph_store.append_chain(chain)
    graph_store.append_coverage(cov)
    graph_store.append_checkpoint(chk)

    assert json.loads(graph_store.format_path.read_text(encoding="utf-8")) == {"version": 1}
    assert graph_store.read_nodes() == [node]
    assert graph_store.read_chains() == [chain]
    assert graph_store.read_coverage() == [cov]
    assert graph_store.read_checkpoints() == [chk]

    graph_store.rewrite_chains([])
    assert graph_store.read_chains() == []

    graph_store.format_path.write_text('{"version": 2}\n', encoding="utf-8")
    with pytest.raises(UnsupportedFormatVersionError):
        graph_store.read_nodes()


def test_index_store_bind_rebind_pending_and_self_heal(data_dir: Path) -> None:
    sessions = SessionStore(data_dir)
    c1 = sessions.create_session(
        "Session 1",
        hermes=HermesSessionMeta(status="active", phase="probe", conversation_ids=("conv_a",)),
    )
    index = IndexStore(data_dir, sessions)

    # Missing index self-heals from chats/
    assert index.get_active_chat_id("conv_a") == c1.id
    assert index.get_last_active_chat_id() == c1.id

    # Rebind across compaction
    assert index.rebind_conversation("conv_a", "conv_b") == c1.id
    assert index.get_active_chat_id("conv_a") is None
    assert index.get_active_chat_id("conv_b") == c1.id

    # Pending sender binding
    index.set_pending_sender("telegram", "user_42", c1.id)
    assert index.pop_pending_sender("telegram", "user_42") == c1.id
    assert index.pop_pending_sender("telegram", "user_42") is None

    # Corrupt index self-heals cleanly
    index.index_path.write_text("{corrupt json", encoding="utf-8")
    assert index.get_active_chat_id("conv_a") == c1.id

    # Deleted chat file is pruned automatically
    (data_dir / "chats" / f"{c1.id}.json").unlink()
    assert index.get_active_chat_id("conv_a") is None
    assert index.get_last_active_chat_id() is None
