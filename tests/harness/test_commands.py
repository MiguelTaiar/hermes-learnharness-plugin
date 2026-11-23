"""Tests for /learn slash command router and LearnHarnessPlugin runtime."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from harness.runtime import LearnHarnessPlugin
from ingestion.errors import UnsafeUrlError
from ingestion.models import IngestedSource
from store.graph import merge_findings
from store.models import AuditVerdicts, ExtractedProposition, SessionFindings
from store.plan import parse_and_create_tree
from tests.harness.conftest import FakeContext


def _fake_ingest(raw_input: str, **_kwargs: Any) -> IngestedSource:
    if "127.0.0.1" in raw_input:
        raise UnsafeUrlError("Blocked loopback URL")
    kind = "youtube" if "youtu" in raw_input else ("url" if raw_input.startswith("http") else "topic")
    return IngestedSource(
        kind=kind,  # type: ignore[arg-type]
        ref=raw_input,
        title=f"Title for {raw_input}",
        user_focus="",
        full_text=f"Body for {raw_input}",
        excerpt=f"Body for {raw_input}",
        truncated=False,
        char_count=20,
        language="en",
        fetched_at="2026-11-22T12:00:00Z",
        status="ok",
        warning=None,
    )


def test_learn_command_full_subcommand_matrix(tmp_path: Path) -> None:
    d1 = tmp_path / "profile1"
    ctx = FakeContext(config={"data_dir": str(d1)})
    plugin = LearnHarnessPlugin(ctx, ingest_fn=_fake_ingest)
    plugin.register_all()

    assert set(ctx.tools.keys()) == {
        "lh_start_session",
        "lh_resume_session",
        "lh_pause_session",
        "lh_complete_session",
        "lh_graph_lookup",
        "lh_probe_question",
        "lh_probe_done",
        "lh_plan_init",
        "lh_teach_question",
    }
    assert set(ctx.hooks.keys()) == {
        "pre_llm_call",
        "pre_tool_call",
        "post_tool_call",
        "post_llm_call",
        "post_compaction",
        "on_session_finalize",
        "on_session_reset",
    }
    assert "learn" in ctx.commands
    assert "learnharness" in ctx.skills
    assert "learnharness_graph_steward" in ctx.aux_tasks
    assert "graph-steward" in ctx.idle_tasks

    cmd = ctx.commands["learn"]["handler"]

    # Empty / help
    assert "LearnHarness commands" in cmd("")
    assert "LearnHarness commands" in cmd("help")

    # Status & list when empty
    assert "No active LearnHarness lesson" in cmd("status", session_id="s1")
    assert "No LearnHarness lessons yet" in cmd("list")

    # Start topic via /learn when session_id is None (pre-session gateway start) + inject_message=False fallback
    ctx.inject_returns = False
    started = cmd(
        "https://youtu.be/dQw4w9WgXcQ",
        source={"user_id": "tg_user_1", "platform": "telegram"},
        platform="telegram",
    )
    assert "Send a reply to start probing." in started
    assert ctx.injected_messages[-1]["origin"] == {"user_id": "tg_user_1", "platform": "telegram"}
    assert ctx.injected_messages[-1]["session_key"] is None

    # Next pre_llm_call promotes pending sender to active session_id
    pre = plugin.hooks.pre_llm_call(
        session_id="tg_sess_1",
        user_message="Ready",
        platform="telegram",
        sender_id="tg_user_1",
        turn_id="t1",
    )
    assert pre is not None
    assert "Phase: PROBE" in pre["context"]

    # Status while active
    status_out = cmd("status", session_id="tg_sess_1")
    assert "Active LearnHarness lesson" in status_out
    assert "Phase: probe" in status_out

    # List shows created session
    assert "Title for https://youtu.be/dQw4w9WgXcQ" in cmd("list")

    # Move session to teach with a tree & pending question, then pause on telegram and resume on desktop
    sessions, graph_store, index = plugin.get_stores()
    chat_id = index.get_active_chat_id("tg_sess_1")
    assert chat_id is not None
    tree = parse_and_create_tree("graph TD\nbase[Base] --> goal[Goal]")
    sessions.update_session(
        chat_id,
        lambda rec: type(rec)(
            id=rec.id,
            title=rec.title,
            created_at=rec.created_at,
            updated_at=rec.updated_at,
            messages=rec.messages,
            tree=tree,
            hermes=type(rec.hermes)(
                schema_version=1,
                status="active",
                phase="teach",
                turn_gate=None,
                last_platform="telegram",
                conversation_ids=rec.hermes.conversation_ids,
                source=rec.hermes.source,
                pending_question={"kind": "teach", "question": "Why base?"},
            ),
        ),
    )

    paused = cmd("pause", session_id="tg_sess_1")
    assert "Paused LearnHarness lesson" in paused
    assert index.get_active_chat_id("tg_sess_1") is None

    # Resume on desktop with inject_message=True and session_key set
    ctx.inject_returns = True
    resumed = cmd("resume", session_id="desk_sess_1", session_key="desk_key", platform="desktop")
    assert f"Resumed LearnHarness lesson `{chat_id}`" in resumed
    assert "phase: teach" in resumed
    assert "Pending question: Why base?" in resumed
    assert ctx.injected_messages[-1]["session_key"] == "desk_key"
    assert ctx.injected_messages[-1]["origin"] is None

    # Seed Knowledge Graph and test /learn graph + /learn graph <query>
    merge_findings(
        chat_id,
        SessionFindings(
            propositions=(
                ExtractedProposition(
                    id="p1",
                    name="Chain Rule",
                    statement="Composite derivatives multiply local rates.",
                    message_id="msg_1",
                ),
            ),
            chains=(),
        ),
        AuditVerdicts(links=()),
        graph_store,
        folded_at="2026-11-22T12:05:00Z",
    )
    assert "1 proposition(s)" in cmd("graph")
    assert "Chain Rule" in cmd("graph composite")
    assert "No Knowledge Graph propositions matched" in cmd("graph zzznotfound")

    # End lesson
    ended = cmd("end", session_id="desk_sess_1")
    assert f"Completed LearnHarness lesson `{chat_id}`" in ended

    # Unsafe URL returns clean user error
    err = cmd("http://127.0.0.1/admin", session_id="desk_sess_1")
    assert "Blocked loopback URL" in err


def test_runtime_reads_data_dir_lazily_without_cross_profile_caching(tmp_path: Path) -> None:
    d1 = tmp_path / "profile_a"
    d2 = tmp_path / "profile_b"
    ctx = FakeContext(config={"data_dir": str(d1)})
    plugin = LearnHarnessPlugin(ctx, ingest_fn=_fake_ingest)

    assert plugin.resolve_data_dir() == d1.resolve()
    s1, _, _ = plugin.get_stores()
    s1.create_session("Profile A Lesson")

    # Switch profile config dynamically
    ctx.config["data_dir"] = str(d2)
    assert plugin.resolve_data_dir() == d2.resolve()
    s2, _, _ = plugin.get_stores()
    assert s2.list_chat_records() == []
