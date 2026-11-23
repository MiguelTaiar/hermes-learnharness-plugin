"""Tests for phase directives, bounded <learnharness_state> renderer, and bundled SKILL.md."""

from __future__ import annotations

from pathlib import Path

from harness.prompts import (
    MAX_STATE_CHARS,
    format_plan_summary,
    render_turn_state,
)
from store.models import (
    ChatRecord,
    GraphNode,
    HermesSessionMeta,
    PlanEdge,
    PlanNode,
    PlanTree,
    ProvenancePoint,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_render_turn_state_respects_strict_6500_char_cap_under_worst_case() -> None:
    nodes = tuple(
        PlanNode(id=f"node_{i}", title=f"Concept number {i} with long description")
        for i in range(35)
    )
    edges = tuple(PlanEdge(from_id=f"node_{i}", to_id=f"node_{i + 1}") for i in range(34))
    tree = PlanTree(nodes=nodes, edges=edges, version=3)

    record = ChatRecord(
        id="chat_0123456789ab",
        title="Worst Case Stress Lesson",
        created_at="2026-11-22T10:00:00Z",
        updated_at="2026-11-22T10:10:00Z",
        messages=(
            {
                "id": "msg_1",
                "role": "assistant",
                "content": [
                    {
                        "type": "toolCall",
                        "id": "c1",
                        "name": "lh_teach_question",
                        "arguments": {"node_id": "node_10"},
                    }
                ],
            },
        ),
        tree=tree,
        hermes=HermesSessionMeta(
            status="active",
            phase="teach",
            probe_summary="Long probe summary: " + ("x " * 1500),
        ),
    )

    graph_hits = [
        GraphNode(
            id=f"n_{i:010d}",
            name=f"Concept {i}",
            statement="Detailed proposition statement " * 12,
            aliases=(f"Alias {i}",),
            created_at="2026-11-22T09:00:00Z",
            provenance=(ProvenancePoint("chat_prev00000001", "msg_p1"),),
        )
        for i in range(20)
    ]

    pending = {
        "kind": "teach",
        "question_type": "check",
        "node_id": "node_10",
        "question": "Why must gradients flow through residual connections?",
        "committed_answer": "Identity skip paths preserve gradient magnitude across deep layers.",
        "misconception_signals": ["Confuses skip connections with dropout"],
    }

    rendered = render_turn_state(
        record,
        graph_hits=graph_hits,
        source_excerpt="Source text. " * 1000,
        pending_question=pending,
        missed_question_nudge=True,
    )

    assert len(rendered) <= MAX_STATE_CHARS
    assert rendered.startswith("<learnharness_state>")
    assert rendered.endswith("</learnharness_state>")
    assert "Phase: TEACH" in rendered
    assert "Identity skip paths preserve gradient magnitude" in rendered
    assert "Confuses skip connections with dropout" in rendered
    assert (
        "CORRECTION: Your previous teach turn ended without calling `lh_teach_question`" in rendered
    )


def test_render_turn_state_phase_directives_and_plan_statuses() -> None:
    tree = PlanTree(
        nodes=(
            PlanNode(id="root-truth", title="Root Truth"),
            PlanNode(id="next-step", title="Next Step"),
            PlanNode(id="final-goal", title="Final Goal"),
        ),
        edges=(PlanEdge("root-truth", "next-step"), PlanEdge("next-step", "final-goal")),
        version=1,
    )
    probe_rec = ChatRecord(
        id="chat_aaaabbbbcccc",
        title="Gradient Descent",
        created_at="2026-11-22T10:00:00Z",
        updated_at="2026-11-22T10:00:00Z",
        messages=(),
        hermes=HermesSessionMeta(status="active", phase="probe"),
    )
    probe_state = render_turn_state(probe_rec, source_excerpt="Short source text")
    assert "Phase: PROBE" in probe_state
    assert "lh_probe_done" in probe_state
    assert "Zero enthusiasm" in probe_state

    plan_rec = ChatRecord(
        id="chat_aaaabbbbcccc",
        title="Gradient Descent",
        created_at="2026-11-22T10:00:00Z",
        updated_at="2026-11-22T10:00:00Z",
        messages=(),
        tree=tree,
        hermes=HermesSessionMeta(status="active", phase="plan", probe_summary="Knows derivatives."),
    )
    plan_state = render_turn_state(plan_rec)
    assert "Phase: PLAN" in plan_state
    assert "Knows derivatives." in plan_state
    assert "[upcoming] root-truth" in plan_state

    summary = format_plan_summary(
        tree,
        [
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "toolCall",
                        "name": "lh_teach_question",
                        "arguments": {"node_id": "root-truth"},
                    },
                    {
                        "type": "toolCall",
                        "name": "lh_teach_question",
                        "arguments": {"node_id": "next-step"},
                    },
                ],
            }
        ],
    )
    assert "[visited] root-truth" in summary
    assert "[current] next-step" in summary
    assert "[upcoming] final-goal" in summary


def test_bundled_skill_has_valid_frontmatter_and_methodology() -> None:
    skill_path = REPO_ROOT / "skills" / "learnharness" / "SKILL.md"
    assert skill_path.is_file()
    text = skill_path.read_text(encoding="utf-8")
    assert text.startswith("---\n")
    parts = text.split("---\n", 2)
    assert len(parts) == 3
    frontmatter = parts[1]
    assert "name: learnharness" in frontmatter
    assert "description:" in frontmatter
    body = parts[2]
    for required in (
        "lh_probe_question",
        "lh_probe_done",
        "lh_plan_init",
        "lh_teach_question",
        "lh_complete_session",
        "lh_pause_session",
    ):
        assert required in body
