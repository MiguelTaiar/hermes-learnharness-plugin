"""Tests for all 9 LearnHarness tool schemas and handlers."""

from __future__ import annotations

import json
from typing import Any

from harness.schemas import TOOL_SCHEMAS
from harness.state_machine import LH_TOOLS
from harness.tools import build_tool_handlers
from ingestion.errors import UnsafeUrlError
from store.graph import merge_findings
from store.models import AuditVerdicts, ExtractedProposition, SessionFindings


def _loads(raw: str) -> dict[str, Any]:
    parsed = json.loads(raw)
    assert isinstance(parsed, dict)
    return parsed


def test_tool_schemas_match_exact_nine_lh_tools() -> None:
    assert set(TOOL_SCHEMAS.keys()) == LH_TOOLS
    for name, schema in TOOL_SCHEMAS.items():
        assert schema["name"] == name
        assert schema["description"]
        assert schema["parameters"]["type"] == "object"


def test_full_tool_lifecycle_happy_path_and_gates(tool_runtime: Any) -> None:
    handlers = build_tool_handlers(tool_runtime)
    sid = "sess_001"

    # Start session
    start_res = _loads(
        handlers["lh_start_session"](
            {"input": "Backpropagation"},
            session_id=sid,
            platform="cli",
        )
    )
    assert start_res["ok"] is True
    assert start_res["phase"] == "probe"
    chat_id = start_res["chat_id"]

    # Probe question -> turn_gate blocks second probe question & probe_done
    q_res = _loads(
        handlers["lh_probe_question"](
            {"question": "What does the derivative of f(g(x)) depend on?"},
            session_id=sid,
        )
    )
    assert q_res["ok"] is True
    assert q_res["turn_gate"] == "awaiting_probe_answer"

    q2_res = _loads(handlers["lh_probe_question"]({"question": "Second question?"}, session_id=sid))
    assert q2_res["ok"] is False

    done_blocked = _loads(handlers["lh_probe_done"]({"goal": "G", "summary": "S"}, session_id=sid))
    assert done_blocked["ok"] is False

    # Simulate next learner turn clearing turn_gate
    tool_runtime.sessions.update_session(
        chat_id,
        lambda rec: type(rec)(
            id=rec.id,
            title=rec.title,
            created_at=rec.created_at,
            updated_at=rec.updated_at,
            messages=rec.messages,
            version=rec.version,
            kind=rec.kind,
            tree=rec.tree,
            extractions=rec.extractions,
            hermes=type(rec.hermes)(
                schema_version=rec.hermes.schema_version,
                status=rec.hermes.status,
                phase=rec.hermes.phase,
                turn_gate=None,
                last_platform=rec.hermes.last_platform,
                conversation_ids=rec.hermes.conversation_ids,
                source=rec.hermes.source,
                probe_summary=rec.hermes.probe_summary,
                pending_question=rec.hermes.pending_question,
                extra=rec.hermes.extra,
            ),
            extra=rec.extra,
        ),
    )

    done_res = _loads(
        handlers["lh_probe_done"](
            {
                "goal": "Understand backprop via chain rule",
                "summary": "Knows single-variable derivatives, shaky on multi-variable chain rule.",
                "foundations_held": ["single-variable derivative"],
                "gaps": ["computational graph accumulation"],
            },
            session_id=sid,
        )
    )
    assert done_res["ok"] is True
    assert done_res["phase"] == "plan"

    # Bad Mermaid plan returns 1-based line-numbered errors without mutating session
    bad_plan = _loads(
        handlers["lh_plan_init"](
            {"mermaid": "graph TD\nBadSlug[Bad] --> BadSlug\n"},
            session_id=sid,
        )
    )
    assert bad_plan["ok"] is False
    assert len(bad_plan["errors"]) >= 1
    assert "line 2" in bad_plan["errors"][0]

    # Valid Mermaid plan sets awaiting_plan_confirmation
    good_plan = _loads(
        handlers["lh_plan_init"](
            {
                "mermaid": "graph TD\nlocal-slope[Local Slope] --> chain-rule[Chain Rule]",
                "approach": "Start from local linear approximation.",
            },
            session_id=sid,
        )
    )
    assert good_plan["ok"] is True
    assert good_plan["version"] == 1
    assert good_plan["awaiting_confirmation"] is True

    # Cannot teach on the same turn plan was presented
    teach_blocked = _loads(
        handlers["lh_teach_question"](
            {
                "node_id": "local-slope",
                "question_type": "predict",
                "question": "Predict?",
                "committed_answer": "Answer",
            },
            session_id=sid,
        )
    )
    assert teach_blocked["ok"] is False
    assert "confirm" in teach_blocked["error"].lower()

    # Clear turn_gate for learner confirmation turn
    tool_runtime.sessions.update_session(
        chat_id,
        lambda rec: type(rec)(
            id=rec.id,
            title=rec.title,
            created_at=rec.created_at,
            updated_at=rec.updated_at,
            messages=rec.messages,
            version=rec.version,
            kind=rec.kind,
            tree=rec.tree,
            extractions=rec.extractions,
            hermes=type(rec.hermes)(
                schema_version=rec.hermes.schema_version,
                status=rec.hermes.status,
                phase=rec.hermes.phase,
                turn_gate=None,
                last_platform=rec.hermes.last_platform,
                conversation_ids=rec.hermes.conversation_ids,
                source=rec.hermes.source,
                probe_summary=rec.hermes.probe_summary,
                pending_question=rec.hermes.pending_question,
                extra=rec.hermes.extra,
            ),
            extra=rec.extra,
        ),
    )

    # Invalid node_id rejected with valid slugs listed
    bad_node = _loads(
        handlers["lh_teach_question"](
            {
                "node_id": "unknown-slug",
                "question_type": "predict",
                "question": "What happens?",
                "committed_answer": "Slope multiplies.",
            },
            session_id=sid,
        )
    )
    assert bad_node["ok"] is False
    assert "local-slope" in bad_node["valid_node_ids"]

    # Valid teach question transitions plan -> teach
    teach_ok = _loads(
        handlers["lh_teach_question"](
            {
                "node_id": "local-slope",
                "question_type": "predict",
                "question": "If x nudges by dx, how much does y=3x nudge?",
                "committed_answer": "By 3*dx.",
                "misconception_signals": ["Confuses slope with y-intercept"],
            },
            session_id=sid,
        )
    )
    assert teach_ok["ok"] is True
    assert teach_ok["phase"] == "teach"
    assert teach_ok["turn_gate"] == "awaiting_teach_answer"

    # Mid-lesson restructure allowed in teach without forcing pause
    replan = _loads(
        handlers["lh_plan_init"](
            {
                "mermaid": (
                    "graph TD\n"
                    "nudge[Small Nudge] --> local-slope[Local Slope] --> chain-rule[Chain Rule]"
                )
            },
            session_id=sid,
        )
    )
    assert replan["ok"] is True
    assert replan["version"] == 2
    assert replan["awaiting_confirmation"] is False

    # Pause & cross-channel resume preserve teach phase and tree
    pause_res = _loads(handlers["lh_pause_session"]({"reason": "errand"}, session_id=sid))
    assert pause_res["ok"] is True
    assert pause_res["status"] == "paused"
    assert tool_runtime.index.get_active_chat_id(sid) is None

    resume_res = _loads(
        handlers["lh_resume_session"](
            {"chat_id": chat_id},
            session_id="sess_desktop",
            platform="desktop",
        )
    )
    assert resume_res["ok"] is True
    assert resume_res["phase"] == "teach"
    assert "[upcoming] nudge" in resume_res["plan_summary"]

    # Complete session triggers background extraction
    done_sess = _loads(
        handlers["lh_complete_session"](
            {"summary": "Mastered local slope and chain rule."},
            session_id="sess_desktop",
        )
    )
    assert done_sess["ok"] is True
    assert done_sess["status"] == "completed"
    assert done_sess["extraction_triggered"] is True
    assert tool_runtime.triggered_extractions == [chat_id]
    assert tool_runtime.index.get_active_chat_id("sess_desktop") is None


def test_graph_lookup_and_error_resilience(tool_runtime: Any) -> None:
    handlers = build_tool_handlers(tool_runtime)

    # Seed one node in GraphStore
    rec = tool_runtime.sessions.create_session("Linear Algebra")
    merge_findings(
        rec.id,
        SessionFindings(
            propositions=(
                ExtractedProposition(
                    id="p1",
                    name="Dot Product",
                    statement="Dot product measures alignment weighted by lengths.",
                    message_id="msg_1",
                ),
            ),
            chains=(),
        ),
        AuditVerdicts(links=()),
        tool_runtime.graph,
        folded_at="2026-11-22T12:00:00Z",
    )

    overview = _loads(handlers["lh_graph_lookup"]({}))
    assert overview["ok"] is True
    assert overview["proposition_count"] == 1

    search = _loads(handlers["lh_graph_lookup"]({"query": "alignment"}))
    assert search["ok"] is True
    assert len(search["matches"]) == 1
    assert search["matches"][0]["name"] == "Dot Product"

    # Ingestion failure returns JSON error, never raises
    tool_runtime.ingest_error = UnsafeUrlError("Blocked private IP")
    bad_start = _loads(handlers["lh_start_session"]({"input": "http://127.0.0.1/secret"}))
    assert bad_start["ok"] is False
    assert "Blocked private IP" in bad_start["error"]

    # Unexpected internal exception never escapes handler
    class BrokenRuntime:
        def get_stores(self) -> Any:
            raise RuntimeError("boom")

    broken_handlers = build_tool_handlers(BrokenRuntime())  # type: ignore[arg-type]
    res = _loads(broken_handlers["lh_graph_lookup"]({}))
    assert res["ok"] is False
    assert "boom" in res["error"]


def test_tool_validation_edges_and_session_switching(tool_runtime: Any) -> None:
    handlers = build_tool_handlers(tool_runtime)
    sid = "sess_edges"

    # Empty / missing checks
    assert _loads(handlers["lh_start_session"]({"input": ""}))["ok"] is False
    assert _loads(handlers["lh_resume_session"]({}, session_id=sid))["ok"] is False
    assert _loads(handlers["lh_resume_session"]({"chat_id": "chat_000000000000"}))["ok"] is False
    assert _loads(handlers["lh_pause_session"]({}, session_id=sid))["ok"] is False
    assert _loads(handlers["lh_complete_session"]({}, session_id=sid))["ok"] is False
    assert _loads(handlers["lh_probe_question"]({"question": "Q"}, session_id=sid))["ok"] is False
    assert (
        _loads(handlers["lh_probe_done"]({"goal": "G", "summary": "S"}, session_id=sid))["ok"]
        is False
    )
    assert (
        _loads(handlers["lh_plan_init"]({"mermaid": "graph TD\na[A]"}, session_id=sid))["ok"]
        is False
    )

    # Start session 1, then start session 2 on same sid (auto-pauses session 1)
    s1 = _loads(handlers["lh_start_session"]({"input": "Topic One"}, session_id=sid))
    assert s1["ok"] is True
    s2 = _loads(handlers["lh_start_session"]({"input": "Topic Two"}, session_id=sid))
    assert s2["ok"] is True
    assert tool_runtime.sessions.get_session(s1["chat_id"]).hermes.status == "paused"

    # Empty probe fields
    assert _loads(handlers["lh_probe_question"]({"question": ""}, session_id=sid))["ok"] is False
    assert (
        _loads(handlers["lh_probe_done"]({"goal": "", "summary": "S"}, session_id=sid))["ok"]
        is False
    )
    assert (
        _loads(handlers["lh_probe_done"]({"goal": "G", "summary": "S"}, session_id=sid))["ok"]
        is True
    )

    # Empty mermaid and PlanTree cycle error
    assert _loads(handlers["lh_plan_init"]({"mermaid": ""}, session_id=sid))["ok"] is False
    cycle = _loads(
        handlers["lh_plan_init"]({"mermaid": "graph TD\na[A] --> b[B]\nb --> a"}, session_id=sid)
    )
    assert cycle["ok"] is False
    assert "cycle" in cycle["errors"][0].lower()

    # Valid plan + clear turn_gate -> invalid question_type & empty committed_answer
    assert (
        _loads(handlers["lh_plan_init"]({"mermaid": "graph TD\na[A]"}, session_id=sid))["ok"]
        is True
    )
    tool_runtime.sessions.update_session(
        s2["chat_id"],
        lambda rec: type(rec)(
            id=rec.id,
            title=rec.title,
            created_at=rec.created_at,
            updated_at=rec.updated_at,
            messages=rec.messages,
            tree=rec.tree,
            hermes=type(rec.hermes)(
                status="active", phase="plan", turn_gate=None, conversation_ids=(sid,)
            ),
        ),
    )
    assert (
        _loads(
            handlers["lh_teach_question"](
                {"node_id": "a", "question_type": "bad", "question": "Q", "committed_answer": "A"},
                session_id=sid,
            )
        )["ok"]
        is False
    )
    assert (
        _loads(
            handlers["lh_teach_question"](
                {"node_id": "a", "question_type": "check", "question": "Q", "committed_answer": ""},
                session_id=sid,
            )
        )["ok"]
        is False
    )

    # Start & resume without session_id use set_last_active path
    s_nosid = _loads(handlers["lh_start_session"]({"input": "No Session ID", "title": "Explicit"}))
    assert s_nosid["ok"] is True
    assert s_nosid["title"] == "Explicit"
    r_nosid = _loads(handlers["lh_resume_session"]({}))
    assert r_nosid["ok"] is True
    assert r_nosid["chat_id"] == s_nosid["chat_id"]

    # Every handler catches unexpected runtime errors cleanly
    class _Boom:
        def get_stores(self) -> Any:
            raise RuntimeError("store boom")

    bh = build_tool_handlers(_Boom())  # type: ignore[arg-type]
    for name, fn in bh.items():
        res = _loads(
            fn({"input": "x", "question": "q", "goal": "g", "summary": "s", "mermaid": "m"})
        )
        assert res["ok"] is False, f"{name} did not return ok=False on exception"
