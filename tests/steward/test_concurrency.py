"""Concurrency tests for GraphSteward single-flight guard and serialized audit+merge lock."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

from steward.models import StewardConfig, StructuredCallResult
from steward.pipeline import GraphSteward
from store import GraphStore, SessionStore, get_graph
from tests.steward.conftest import RecordedLlmCall, ScriptedLlmClient, json_result


def _assistant_msg(mid: str, text: str) -> dict[str, object]:
    return {
        "id": mid,
        "role": "assistant",
        "content": [{"type": "text", "text": text}],
        "timestamp": 1763829000000,
    }


def test_single_flight_rejects_duplicate_concurrent_extract_for_same_chat(
    stores: tuple[SessionStore, GraphStore],
) -> None:
    sessions, graph_store = stores
    chat = sessions.create_session(
        "Single Flight",
        messages=[_assistant_msg("m1", "Backpropagation applies the chain rule.")],
    )
    entered = threading.Event()
    release = threading.Event()

    def responder(_call: RecordedLlmCall) -> StructuredCallResult:
        entered.set()
        assert release.wait(timeout=5)
        return json_result(
            {
                "propositions": [
                    {
                        "id": "p1",
                        "name": "Backpropagation",
                        "statement": "Backpropagation applies the chain rule.",
                        "messageId": "m1",
                    }
                ],
                "chains": [],
            }
        )

    steward = GraphSteward(sessions, graph_store, ScriptedLlmClient(responder))
    results: list[str] = []

    def run_first() -> None:
        results.append(steward.extract_chat(chat.id).status)

    t1 = threading.Thread(target=run_first)
    t1.start()
    assert entered.wait(timeout=5)
    second = steward.extract_chat(chat.id)
    assert second.status == "skipped_in_flight"
    release.set()
    t1.join(timeout=5)
    assert results == ["extracted"]


def test_overlapping_concurrent_sessions_serialize_audit_merge_and_deduplicate_nodes(
    stores: tuple[SessionStore, GraphStore],
) -> None:
    sessions, graph_store = stores
    chat_a = sessions.create_session(
        "Lesson A",
        messages=[
            _assistant_msg("ma", "Gradient descent moves opposite the gradient to minimize loss.")
        ],
    )
    chat_b = sessions.create_session(
        "Lesson B",
        messages=[
            _assistant_msg("mb", "Stepping in the negative gradient direction reduces loss.")
        ],
    )

    # Both Extractors run in parallel and meet at the barrier BEFORE audit+merge.
    extractor_barrier = threading.Barrier(2, timeout=5)

    def responder(call: RecordedLlmCall) -> StructuredCallResult:
        if call.schema_name == "session_findings":
            extractor_barrier.wait()
            mid = "ma" if "Gradient descent moves opposite" in call.user_text else "mb"
            return json_result(
                {
                    "propositions": [
                        {
                            "id": "p1",
                            "name": "Gradient Descent",
                            "statement": "Moving opposite the gradient reduces loss locally.",
                            "messageId": mid,
                        }
                    ],
                    "chains": [],
                }
            )
        # Second session's Auditor must see the first session's newly minted n_ node and link to it.
        nodes = get_graph(graph_store).nodes
        assert len(nodes) == 1
        return json_result({"links": [{"id": "p1", "linkTo": nodes[0].id}]})

    steward = GraphSteward(
        sessions,
        graph_store,
        ScriptedLlmClient(responder),
        config=StewardConfig(),
    )

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(steward.extract_chat, [chat_a.id, chat_b.id]))

    assert all(o.status == "extracted" for o in outcomes)
    merged = get_graph(graph_store)
    assert len(merged.nodes) == 1
    assert len(merged.nodes[0].provenance) == 2
