"""Tests for GraphSteward 3-stage pipeline, retries, empty short-circuits, and idle sweep."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from steward.models import StewardConfig
from steward.pipeline import GraphSteward
from store import GraphStore, HermesSessionMeta, SessionStore, get_graph
from tests.steward.conftest import RecordedLlmCall, ScriptedLlmClient, json_result


def _assistant_msg(mid: str, text: str) -> dict[str, object]:
    return {
        "id": mid,
        "role": "assistant",
        "content": [{"type": "text", "text": text}],
        "timestamp": 1763829000000,
    }


def test_pipeline_skips_auditor_on_empty_graph_and_handles_multi_batch_digest(
    stores: tuple[SessionStore, GraphStore],
) -> None:
    sessions, graph_store = stores
    chat = sessions.create_session(
        "Transformers",
        messages=[
            _assistant_msg("m1", "Tokens emit query and key vectors. " + ("x" * 160)),
            _assistant_msg("m2", "Dot product of queries and keys gives attention logits. " + ("y" * 160)),
        ],
    )

    def responder(call: RecordedLlmCall) -> object:
        assert call.schema_name == "session_findings"
        if "m1" in call.user_text and "m2" not in call.user_text:
            return json_result(
                {
                    "propositions": [
                        {
                            "id": "p1",
                            "name": "QKV Projections",
                            "statement": "Tokens project into query and key vectors.",
                            "messageId": "m1",
                        }
                    ],
                    "chains": [],
                }
            )
        # Second batch must carry THE GRAPH SO FAR with minted n_ id from batch 1
        assert "THE GRAPH SO FAR" in call.user_text
        existing = get_graph(graph_store).nodes[0].id
        return json_result(
            {
                "propositions": [
                    {
                        "id": "p2",
                        "name": "Attention Logits",
                        "statement": "Dot products of queries and keys produce attention logits.",
                        "messageId": "m2",
                    }
                ],
                "chains": [{"premises": [existing], "conclusion": "p2"}],
            }
        )

    llm = ScriptedLlmClient(responder)
    steward = GraphSteward(
        sessions,
        graph_store,
        llm,  # type: ignore[arg-type]
        config=StewardConfig(chunk_token_budget=60),
    )
    outcome = steward.extract_chat(chat.id)
    assert outcome.status == "extracted"
    assert outcome.batches_processed == 2
    assert outcome.nodes_added == 2
    assert outcome.chains_added == 1
    assert outcome.auditor_usage.calls == 0

    reloaded = sessions.get_session(chat.id)
    assert len(reloaded.extractions) == 1
    assert steward.extract_chat(chat.id).status == "up_to_date"


def test_pipeline_retries_validation_error_and_leaves_failed_batch_uncovered(
    stores: tuple[SessionStore, GraphStore],
) -> None:
    sessions, graph_store = stores
    chat = sessions.create_session("Retry Test", messages=[_assistant_msg("m1", "Gradient descent updates weights.")])

    # Attempt 1 bad messageId -> Attempt 2 succeeds
    llm_ok = ScriptedLlmClient(
        [
            json_result(
                {
                    "propositions": [
                        {"id": "p1", "name": "GD", "statement": "GD updates weights.", "messageId": "wrong_id"}
                    ],
                    "chains": [],
                }
            ),
            json_result(
                {
                    "propositions": [
                        {"id": "p1", "name": "GD", "statement": "GD updates weights.", "messageId": "m1"}
                    ],
                    "chains": [],
                }
            ),
        ]
    )
    steward_ok = GraphSteward(sessions, graph_store, llm_ok, config=StewardConfig(max_validation_retries=1))
    assert steward_ok.extract_chat(chat.id).status == "extracted"
    assert "VALIDATION ERROR" in llm_ok.calls[1].user_text

    # Exhausted retries must NOT write coverage.jsonl
    chat2 = sessions.create_session("Fail Test", messages=[_assistant_msg("m2", "Softmax normalizes logits.")])
    llm_fail = ScriptedLlmClient(
        [
            json_result({"propositions": []}),  # missing chains!
            json_result({"propositions": []}),
        ]
    )
    steward_fail = GraphSteward(sessions, graph_store, llm_fail, config=StewardConfig(max_validation_retries=1))
    fail_outcome = steward_fail.extract_chat(chat2.id)
    assert fail_outcome.status == "failed"
    assert all(e.chat_id != chat2.id for e in graph_store.read_coverage())


def test_pipeline_empty_findings_checkpoints_and_idle_sweep_skips_active(
    stores: tuple[SessionStore, GraphStore],
) -> None:
    sessions, graph_store = stores
    now = datetime.now(UTC)
    recent_iso = now.isoformat().replace("+00:00", "Z")
    stale_iso = (now - timedelta(hours=2)).isoformat().replace("+00:00", "Z")

    active_chat = sessions.create_session(
        "Active Chat",
        hermes=HermesSessionMeta(status="active", phase="teach"),
        messages=[_assistant_msg("m1", "Great question, let's begin.")],
        now_iso=recent_iso,
    )
    paused_chat = sessions.create_session(
        "Paused Chat",
        hermes=HermesSessionMeta(status="paused", phase="teach"),
        messages=[_assistant_msg("m2", "Okay, we will continue later.")],
        now_iso=stale_iso,
    )

    llm = ScriptedLlmClient([json_result({"propositions": [], "chains": []})])
    steward = GraphSteward(sessions, graph_store, llm, config=StewardConfig(idle_min_idle_hours=0.5))

    outcomes = steward.sweep_uncovered_sessions(now=now)
    assert len(outcomes) == 1
    assert outcomes[0].chat_id == paused_chat.id
    assert outcomes[0].status == "extracted"
    assert any(e.chat_id == paused_chat.id for e in graph_store.read_coverage())
    assert all(e.chat_id != active_chat.id for e in graph_store.read_coverage())
