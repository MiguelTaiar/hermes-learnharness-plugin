"""Tests for all 7 LearnHarness lifecycle hooks and v1 transcript persistence."""

from __future__ import annotations

import json
from typing import Any

from harness.hooks import LearnHarnessHooks
from harness.prompts import MAX_STATE_CHARS
from harness.tools import build_tool_handlers
from store.models import ChatRecord, HermesSessionMeta
from store.plan import parse_and_create_tree


def test_inactive_session_pre_llm_call_returns_none(tool_runtime: Any) -> None:
    hooks = LearnHarnessHooks(tool_runtime)
    res = hooks.pre_llm_call(
        session_id="normal_chat_1",
        user_message="Summarize this repo",
        platform="cli",
        turn_id="t1",
    )
    assert res is None


def test_pending_sender_promotion_and_gateway_user_isolation(tool_runtime: Any) -> None:
    hooks = LearnHarnessHooks(tool_runtime)
    rec = tool_runtime.sessions.create_session(
        "Transformers",
        hermes=HermesSessionMeta(status="active", phase="probe", last_platform="telegram"),
    )
    tool_runtime.index.set_pending_sender("telegram", "user_42", rec.id)

    # Another telegram user must NOT steal user_42's pending lesson
    other = hooks.pre_llm_call(
        session_id="tg_sess_99",
        user_message="hi",
        platform="telegram",
        sender_id="user_99",
        turn_id="t1",
    )
    assert other is None

    # Matching user_42 promotes pending lesson cleanly
    promoted = hooks.pre_llm_call(
        session_id="tg_sess_42",
        user_message="Ready with sk-secret-token",
        platform="telegram",
        sender_id="user_42",
        turn_id="t1",
    )
    assert promoted is not None
    assert "<learnharness_state>" in promoted["context"]
    assert len(promoted["context"]) <= MAX_STATE_CHARS
    assert tool_runtime.index.get_active_chat_id("tg_sess_42") == rec.id

    saved = tool_runtime.sessions.get_session(rec.id)
    assert "tg_sess_42" in saved.hermes.conversation_ids
    assert saved.messages[0]["role"] == "user"
    assert "sk-secret-token" not in saved.messages[0]["content"]
    assert "«redacted:sk-…»" in saved.messages[0]["content"]


def test_pre_tool_call_enforces_lh_gates_and_fails_open_for_other_tools(tool_runtime: Any) -> None:
    hooks = LearnHarnessHooks(tool_runtime)
    handlers = build_tool_handlers(tool_runtime)
    sid = "sess_gate"

    # Non-lh tools allowed even with no active session
    assert hooks.pre_tool_call(tool_name="read_file", args={"path": "a.py"}, session_id=sid) is None
    # lh_probe_question blocked when no active session
    blocked_inactive = hooks.pre_tool_call(
        tool_name="lh_probe_question", args={"question": "Q?"}, session_id=sid
    )
    assert blocked_inactive is not None
    assert blocked_inactive["action"] == "block"

    start = json.loads(handlers["lh_start_session"]({"input": "Entropy"}, session_id=sid))
    chat_id = start["chat_id"]

    # Plan init blocked in probe
    blocked_plan = hooks.pre_tool_call(
        tool_name="lh_plan_init", args={"mermaid": "graph TD\na[A]"}, session_id=sid
    )
    assert blocked_plan is not None and blocked_plan["action"] == "block"

    # Move to teach with a valid tree
    tree = parse_and_create_tree("graph TD\nroot-truth[Root] --> derived-step[Derived]")
    tool_runtime.sessions.update_session(
        chat_id,
        lambda rec: ChatRecord(
            id=rec.id,
            title=rec.title,
            created_at=rec.created_at,
            updated_at=rec.updated_at,
            messages=rec.messages,
            tree=tree,
            hermes=HermesSessionMeta(
                status="active",
                phase="teach",
                turn_gate=None,
                conversation_ids=(sid,),
            ),
        ),
    )

    # Unknown node_id blocked by pre_tool_call
    bad_node = hooks.pre_tool_call(
        tool_name="lh_teach_question",
        args={"node_id": "nonexistent", "question_type": "check"},
        session_id=sid,
    )
    assert bad_node is not None and bad_node["action"] == "block"
    assert "root-truth" in bad_node["message"]

    # Valid node_id allowed
    assert (
        hooks.pre_tool_call(
            tool_name="lh_teach_question",
            args={"node_id": "root-truth", "question_type": "check"},
            session_id=sid,
        )
        is None
    )

    # Broken runtime: non-lh tools STILL fail open, lh_* tools fail closed
    class BrokenRuntime:
        def get_stores(self) -> Any:
            raise RuntimeError("db offline")

    broken_hooks = LearnHarnessHooks(BrokenRuntime())  # type: ignore[arg-type]
    assert broken_hooks.pre_tool_call(tool_name="terminal", args={}, session_id=sid) is None
    fail_closed = broken_hooks.pre_tool_call(tool_name="lh_teach_question", args={}, session_id=sid)
    assert fail_closed is not None and fail_closed["action"] == "block"


def test_post_tool_and_post_llm_record_v1_transcript_and_missed_question_nudge(
    tool_runtime: Any,
) -> None:
    hooks = LearnHarnessHooks(tool_runtime)
    handlers = build_tool_handlers(tool_runtime)
    sid = "sess_transcript"

    start = json.loads(handlers["lh_start_session"]({"input": "Recursion"}, session_id=sid))
    chat_id = start["chat_id"]

    # Transition to teach
    tree = parse_and_create_tree("graph TD\nbase-case[Base Case] --> step[Inductive Step]")
    tool_runtime.sessions.update_session(
        chat_id,
        lambda rec: ChatRecord(
            id=rec.id,
            title=rec.title,
            created_at=rec.created_at,
            updated_at=rec.updated_at,
            messages=rec.messages,
            tree=tree,
            hermes=HermesSessionMeta(
                status="active",
                phase="teach",
                turn_gate=None,
                conversation_ids=(sid,),
                pending_question={
                    "kind": "teach",
                    "question_type": "check",
                    "node_id": "base-case",
                    "question": "What stops recursion?",
                    "committed_answer": "A base case that returns without recursing.",
                    "misconception_signals": ["Thinks recursion stops automatically at 0"],
                },
            ),
        ),
    )

    # Turn 1: pre_llm_call injects pre-committed answer, clears pending; assistant forgets lh_teach_question
    ctx1 = hooks.pre_llm_call(session_id=sid, user_message="It stops at zero.", turn_id="turn_1")
    assert ctx1 is not None
    assert "A base case that returns without recursing." in ctx1["context"]

    hooks.post_llm_call(
        session_id=sid,
        turn_id="turn_1",
        assistant_response="That's a misconception — it only stops if a base case catches it.",
    )

    # Turn 2: missed_question_nudge fires; assistant calls lh_teach_question + lh_complete_session
    ctx2 = hooks.pre_llm_call(session_id=sid, user_message="Got it.", turn_id="turn_2")
    assert ctx2 is not None
    assert (
        "CORRECTION: Your previous teach turn ended without calling `lh_teach_question`"
        in ctx2["context"]
    )

    q_res = handlers["lh_teach_question"](
        {
            "node_id": "base-case",
            "question_type": "check",
            "question": "Write the base case condition.",
            "committed_answer": "if n <= 0: return 1",
        },
        session_id=sid,
    )
    hooks.post_tool_call(
        tool_name="lh_teach_question",
        args={"node_id": "base-case", "question_type": "check"},
        result=q_res,
        session_id=sid,
        turn_id="turn_2",
        tool_call_id="call_teach_1",
    )
    hooks.post_llm_call(
        session_id=sid,
        turn_id="turn_2",
        assistant_response="Try writing the base case.",
    )

    # Turn 3: complete session mid-turn — post_llm_call STILL records closing turn
    hooks.pre_llm_call(session_id=sid, user_message="if n <= 0: return 1", turn_id="turn_3")
    comp_res = handlers["lh_complete_session"]({"summary": "Solid."}, session_id=sid)
    hooks.post_tool_call(
        tool_name="lh_complete_session",
        args={"summary": "Solid."},
        result=comp_res,
        session_id=sid,
        turn_id="turn_3",
        tool_call_id="call_comp_1",
    )
    hooks.post_llm_call(
        session_id=sid,
        turn_id="turn_3",
        assistant_response="Session complete.",
    )

    final_rec = tool_runtime.sessions.get_session(chat_id)
    assert final_rec.hermes.status == "completed"
    roles = [m["role"] for m in final_rec.messages]
    assert "user" in roles
    assert "assistant" in roles
    assert "toolResult" in roles
    assert final_rec.messages[-1]["role"] == "toolResult"
    assert final_rec.messages[-1]["toolName"] == "lh_complete_session"


def test_post_compaction_and_finalize_reset_hooks(tool_runtime: Any) -> None:
    hooks = LearnHarnessHooks(tool_runtime)
    handlers = build_tool_handlers(tool_runtime)
    start = json.loads(handlers["lh_start_session"]({"input": "Compilers"}, session_id="s_old"))
    chat_id = start["chat_id"]

    # In-place compaction is a no-op
    hooks.post_compaction(session_id="s_old", old_session_id="")
    assert tool_runtime.index.get_active_chat_id("s_old") == chat_id

    # Rotating compaction rebinds s_old -> s_new
    hooks.post_compaction(session_id="s_new", old_session_id="s_old")
    assert tool_runtime.index.get_active_chat_id("s_old") is None
    assert tool_runtime.index.get_active_chat_id("s_new") == chat_id
    assert "s_new" in tool_runtime.sessions.get_session(chat_id).hermes.conversation_ids

    # Finalize pauses active session, unbinds, and triggers extraction
    hooks.on_session_finalize(session_id="s_new")
    assert tool_runtime.index.get_active_chat_id("s_new") is None
    assert tool_runtime.sessions.get_session(chat_id).hermes.status == "paused"
    assert tool_runtime.triggered_extractions == [chat_id]

    assert set(hooks.hooks_map().keys()) == {
        "pre_llm_call",
        "pre_tool_call",
        "post_tool_call",
        "post_llm_call",
        "post_compaction",
        "on_session_finalize",
        "on_session_reset",
    }


def test_hooks_multimodal_local_promotion_reset_and_fail_open_paths(tool_runtime: Any) -> None:
    hooks = LearnHarnessHooks(tool_runtime)
    handlers = build_tool_handlers(tool_runtime)

    # Local CLI pending sender promotion
    rec = tool_runtime.sessions.create_session(
        "Category Theory",
        hermes=HermesSessionMeta(status="active", phase="probe"),
    )
    tool_runtime.index.set_pending_sender("cli", "local", rec.id)
    pre = hooks.pre_llm_call(
        session_id="cli_sess_1",
        user_message=[{"type": "text", "text": "Start now"}, "with extra"],
        platform="cli",
        turn_id="t1",
    )
    assert pre is not None
    assert "Category Theory" in pre["context"]

    # post_tool_call with error JSON & status='error'
    hooks.post_tool_call(
        tool_name="lh_probe_question",
        args={"question": ""},
        result='{"ok": false, "error": "empty"}',
        session_id="cli_sess_1",
        turn_id="t1",
    )
    hooks.post_tool_call(
        tool_name="read_file",
        args={},
        result="ignored",
        session_id="cli_sess_1",
        turn_id="t1",
    )
    hooks.post_llm_call(session_id="cli_sess_1", turn_id="t1", assistant_response="Retry.")

    # on_session_reset pauses active session
    hooks.on_session_reset(session_id="cli_sess_1")
    assert tool_runtime.sessions.get_session(rec.id).hermes.status == "paused"

    # Empty session_id or completed session does not error
    hooks.on_session_finalize(session_id="")
    hooks.post_compaction(session_id="s2", old_session_id="s1")

    # Unknown session on pre_llm_call / post_llm_call returns cleanly
    assert hooks.pre_llm_call(session_id="", user_message="hi") is None
    assert hooks.post_llm_call(session_id="", assistant_response="hi") is None

    # Completed session is not reverted to paused on finalize
    start2 = json.loads(handlers["lh_start_session"]({"input": "Sets"}, session_id="s_done"))
    cid2 = start2["chat_id"]
    tool_runtime.sessions.update_session(
        cid2,
        lambda r: ChatRecord(
            id=r.id,
            title=r.title,
            created_at=r.created_at,
            updated_at=r.updated_at,
            messages=r.messages,
            hermes=HermesSessionMeta(status="completed", phase="teach"),
        ),
    )
    hooks.on_session_finalize(session_id="s_done")
    assert tool_runtime.sessions.get_session(cid2).hermes.status == "completed"

    # Missing chat file on disk is handled cleanly in pre_llm_call, pre_tool_call, post_llm_call
    tool_runtime.index.bind_conversation("s_ghost", cid2)
    (tool_runtime.data_dir / "chats" / f"{cid2}.json").unlink()
    assert hooks.pre_llm_call(session_id="s_ghost", user_message="hi", turn_id="t_g") is None
    assert hooks.pre_tool_call(tool_name="lh_probe_question", session_id="s_ghost") is not None
    hooks.post_tool_call(
        tool_name="lh_probe_question",
        args={},
        result="ok",
        status="error",
        session_id="s_ghost",
        turn_id="t_g",
    )
    hooks.post_llm_call(session_id="s_ghost", turn_id="t_g", assistant_response="hi")
