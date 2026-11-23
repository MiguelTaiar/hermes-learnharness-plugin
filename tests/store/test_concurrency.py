"""Multi-thread and multi-process concurrency stress tests for store."""

from __future__ import annotations

import json
import multiprocessing
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from store import (
    AuditVerdicts,
    CoverageEntry,
    ExtractedChain,
    ExtractedProposition,
    GraphNode,
    GraphStore,
    IndexStore,
    ProvenancePoint,
    SessionFindings,
    SessionStore,
    merge_findings,
    new_graph_node_id,
)


def _mp_worker_append_nodes(data_dir_str: str, worker_idx: int, count: int) -> None:
    graph_store = GraphStore(Path(data_dir_str))
    for i in range(count):
        graph_store.append_node(
            GraphNode(
                id=new_graph_node_id(),
                name=f"W{worker_idx}-N{i}",
                statement=f"Statement {worker_idx}-{i}",
                aliases=(),
                created_at="2026-11-22T00:00:00Z",
                provenance=(ProvenancePoint("chat_111111111111", f"m_{worker_idx}_{i}"),),
            )
        )


def _mp_worker_append_messages(
    data_dir_str: str, chat_id: str, worker_idx: int, count: int
) -> None:
    sessions = SessionStore(Path(data_dir_str))
    for i in range(count):
        sessions.append_messages(
            chat_id,
            [
                {
                    "id": f"msg_{worker_idx}_{i}",
                    "role": "assistant",
                    "content": [{"type": "text", "text": f"Turn {worker_idx}-{i}"}],
                    "timestamp": 1763829000000 + worker_idx * 100 + i,
                }
            ],
        )


def test_multiprocess_concurrent_graph_and_session_writes(data_dir: Path) -> None:
    sessions = SessionStore(data_dir)
    chat = sessions.create_session("Concurrency Test")

    ctx = multiprocessing.get_context("spawn")
    procs = [
        ctx.Process(target=_mp_worker_append_nodes, args=(str(data_dir), w, 10)) for w in range(4)
    ]
    procs.extend(
        ctx.Process(target=_mp_worker_append_messages, args=(str(data_dir), chat.id, w, 5))
        for w in range(4)
    )
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(timeout=30)
        assert proc.exitcode == 0

    graph_store = GraphStore(data_dir)
    nodes = graph_store.read_nodes()
    assert len(nodes) == 40
    assert len({n.id for n in nodes}) == 40

    reloaded = sessions.get_session(chat.id)
    assert len(reloaded.messages) == 20
    assert list(data_dir.rglob("*.tmp")) == []


def test_multithread_index_and_session_updates(data_dir: Path) -> None:
    sessions = SessionStore(data_dir)
    index = IndexStore(data_dir, sessions)
    chat = sessions.create_session("Thread Test")

    def worker(idx: int) -> None:
        index.bind_conversation(f"conv_{idx}", chat.id)
        sessions.append_messages(
            chat.id,
            [{"id": f"msg_t_{idx}", "role": "user", "content": f"hi {idx}", "timestamp": idx}],
        )

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(worker, range(12)))

    reloaded = sessions.get_session(chat.id)
    assert len(reloaded.messages) == 12
    raw_idx = json.loads(index.index_path.read_text(encoding="utf-8"))
    assert len(raw_idx["activeByConversation"]) == 12


def _mp_worker_merge_findings(data_dir_str: str, worker_idx: int) -> None:
    graph_store = GraphStore(Path(data_dir_str))
    chat_id = f"chat_{worker_idx:012x}"
    cov = CoverageEntry(
        chat_id=chat_id,
        message_id=f"msg_{worker_idx}",
        fp=f"fp_{worker_idx}",
        tokens=10,
        extracted_at="2026-11-22T00:00:00Z",
    )
    merge_findings(
        chat_id,
        SessionFindings(
            propositions=(
                ExtractedProposition(
                    "p1",
                    f"Premise {worker_idx}",
                    f"Stmt P {worker_idx}",
                    message_id=f"msg_{worker_idx}",
                ),
                ExtractedProposition(
                    "p2",
                    f"Conclusion {worker_idx}",
                    f"Stmt C {worker_idx}",
                    message_id=f"msg_{worker_idx}",
                ),
            ),
            chains=(ExtractedChain(("p1",), "p2"),),
        ),
        AuditVerdicts(links=()),
        graph_store,
        folded_at="2026-11-22T00:00:00Z",
        coverage=[cov],
        now_iso="2026-11-22T00:00:00Z",
    )


def test_multiprocess_concurrent_merge_findings(data_dir: Path) -> None:
    ctx = multiprocessing.get_context("spawn")
    procs = [
        ctx.Process(target=_mp_worker_merge_findings, args=(str(data_dir), w)) for w in range(4)
    ]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(timeout=30)
        assert proc.exitcode == 0

    graph_store = GraphStore(data_dir)
    assert len(graph_store.read_nodes()) == 8
    assert len(graph_store.read_chains()) == 4
    assert len(graph_store.read_coverage()) == 4
    assert list(data_dir.rglob("*.tmp")) == []
