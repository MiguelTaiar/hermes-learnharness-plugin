"""Tests for store.plan Mermaid parser, DAG validator, and status derivation."""

from __future__ import annotations

import pytest

from store.errors import PlanTreeError
from store.models import PlanEdge, PlanNode
from store.plan import (
    create_tree,
    derive_plan_statuses,
    derived_node_status,
    parse_and_create_tree,
    parse_mermaid_plan,
)


def test_parse_mermaid_plan_supports_headers_comments_labels_arrows_and_chains() -> None:
    mermaid = """
    %% Learning roadmap
    flowchart LR
      basics["Core Basics"] --> mid(Intermediate Idea) -.-> adv[Advanced]
      basics ==> alt("Alternative Path")
      bare_node
    """
    result = parse_mermaid_plan(mermaid)
    assert result.ok is True
    assert result.problems == ()
    assert result.plan is not None
    assert [(n.id, n.title) for n in result.plan.nodes] == [
        ("basics", "Core Basics"),
        ("mid", "Intermediate Idea"),
        ("adv", "Advanced"),
        ("alt", "Alternative Path"),
        ("bare_node", "bare_node"),
    ]
    assert [(e.from_id, e.to_id) for e in result.plan.edges] == [
        ("basics", "mid"),
        ("mid", "adv"),
        ("basics", "alt"),
    ]


def test_parse_mermaid_plan_first_explicit_label_wins_over_bare_id() -> None:
    mermaid = """
    graph TD
      intro
      intro[Introduction] --> next-step[Next Step]
      intro[Ignored Later Title]
    """
    result = parse_mermaid_plan(mermaid)
    assert result.ok is True
    assert result.plan is not None
    assert dict((n.id, n.title) for n in result.plan.nodes) == {
        "intro": "Introduction",
        "next-step": "Next Step",
    }


def test_parse_mermaid_plan_collects_all_line_numbered_problems() -> None:
    mermaid = """
    bad-header
    BadSlug[Title] --> good_slug[Good]
    good_slug --> good_slug
    subgraph foo
    """
    result = parse_mermaid_plan(mermaid)
    assert result.ok is False
    assert len(result.problems) == 4
    assert result.problems[0].startswith("line 2:")
    assert result.problems[1].startswith("line 3:")
    assert "BadSlug" in result.problems[1]
    assert result.problems[2].startswith("line 4:")
    assert "self-loop" in result.problems[2]
    assert result.problems[3].startswith("line 5:")


def test_parse_mermaid_plan_rejects_empty_and_nodeless_plans() -> None:
    assert parse_mermaid_plan("%% only comment\n").ok is False
    nodeless = parse_mermaid_plan("graph TD\n%% no nodes\n")
    assert nodeless.ok is False
    assert "No nodes found" in nodeless.problems[0]


def test_create_tree_rejects_cycles_duplicates_unknown_endpoints_and_increments_version() -> None:
    with pytest.raises(PlanTreeError, match="at least one node"):
        create_tree([], [])

    with pytest.raises(PlanTreeError, match="Duplicate node id"):
        create_tree([PlanNode("a", "A"), PlanNode("a", "A2")], [])

    with pytest.raises(PlanTreeError, match="unknown node id"):
        create_tree([PlanNode("a", "A")], [PlanEdge("a", "missing")])

    with pytest.raises(PlanTreeError, match="self-loop"):
        create_tree([PlanNode("a", "A")], [PlanEdge("a", "a")])

    with pytest.raises(PlanTreeError, match="duplicate edges"):
        create_tree(
            [PlanNode("a", "A"), PlanNode("b", "B")],
            [PlanEdge("a", "b"), PlanEdge("a", "b")],
        )

    with pytest.raises(PlanTreeError, match="create a cycle"):
        create_tree(
            [PlanNode("a", "A"), PlanNode("b", "B"), PlanNode("c", "C")],
            [PlanEdge("a", "b"), PlanEdge("b", "c"), PlanEdge("c", "a")],
        )

    tree_v1 = parse_and_create_tree("graph TD\na[A] --> b[B]")
    assert tree_v1.version == 1
    tree_v2 = parse_and_create_tree(
        "graph TD\na[A] --> b[B]\nb --> c[C]", previous_version=tree_v1.version
    )
    assert tree_v2.version == 2


def test_derive_plan_statuses_handles_stays_revisits_and_pruned_nodes() -> None:
    tree = parse_and_create_tree("graph TD\na[A] --> b[B] --> c[C]")

    initial = derive_plan_statuses(tree, [])
    assert initial.current is None
    assert initial.visited == frozenset()
    assert derived_node_status(initial, "a") == "upcoming"

    messages = [
        {"id": "m1", "role": "user", "content": "Ready"},
        {
            "id": "m2",
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Let's check A."},
                {"type": "toolCall", "id": "c1", "name": "lh_check", "arguments": {"nodeId": "a"}},
            ],
        },
        {
            "id": "m3",
            "role": "assistant",
            "content": [
                {"type": "toolCall", "id": "c2", "name": "quiz", "arguments": {"nodeId": "a"}},
            ],
        },
        {
            "id": "m4",
            "role": "assistant",
            "content": [
                {
                    "type": "toolCall",
                    "id": "c3",
                    "name": "lh_predict",
                    "arguments": {"nodeId": "b"},
                },
                {
                    "type": "toolCall",
                    "id": "c4",
                    "name": "explain",
                    "arguments": {"nodeId": "pruned"},
                },
            ],
        },
        {
            "id": "m5",
            "role": "assistant",
            "content": [
                {"type": "toolCall", "id": "c5", "name": "lh_check", "arguments": {"node_id": "a"}},
            ],
        },
    ]
    statuses = derive_plan_statuses(tree, messages)
    assert statuses.current == "a"
    assert statuses.visited == frozenset({"a", "b"})
    assert derived_node_status(statuses, "a") == "current"
    assert derived_node_status(statuses, "b") == "visited"
    assert derived_node_status(statuses, "c") == "upcoming"


def test_derive_plan_statuses_tracks_lh_teach_question_node_id_and_camel_case() -> None:
    tree = parse_and_create_tree("graph TD\na[A] --> b[B] --> c[C]")
    messages = [
        {
            "id": "m1",
            "role": "assistant",
            "content": [
                {
                    "type": "toolCall",
                    "id": "c1",
                    "name": "lh_teach_question",
                    "arguments": {"node_id": "a", "question_type": "predict"},
                }
            ],
        },
        {
            "id": "m2",
            "role": "assistant",
            "content": [
                {
                    "type": "toolCall",
                    "id": "c2",
                    "name": "lh_teach_question",
                    "arguments": {"nodeId": "b", "question_type": "check"},
                }
            ],
        },
    ]
    statuses = derive_plan_statuses(tree, messages)
    assert statuses.current == "b"
    assert statuses.visited == frozenset({"a"})
    assert derived_node_status(statuses, "c") == "upcoming"
