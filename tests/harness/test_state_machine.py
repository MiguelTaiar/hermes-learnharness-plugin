"""Exhaustive tests for the pure LearnHarness phase state machine and pre_tool_call gate."""

from __future__ import annotations

import pytest

from harness.state_machine import (
    LH_TOOLS,
    GateDecision,
    Phase,
    evaluate_tool_gate,
    next_phase_after_tool,
    validate_teach_node_id,
)


@pytest.mark.parametrize(
    ("tool_name", "phase", "has_tree", "turn_gate", "expected_allowed"),
    [
        # Always-allowed session/graph tools across all 4 states
        ("lh_start_session", None, False, None, True),
        ("lh_start_session", "probe", False, "awaiting_probe_answer", True),
        ("lh_start_session", "plan", True, "awaiting_plan_confirmation", True),
        ("lh_start_session", "teach", True, "awaiting_teach_answer", True),
        ("lh_resume_session", None, False, None, True),
        ("lh_resume_session", "probe", False, None, True),
        ("lh_resume_session", "plan", True, None, True),
        ("lh_resume_session", "teach", True, None, True),
        ("lh_graph_lookup", None, False, None, True),
        ("lh_graph_lookup", "probe", False, "awaiting_probe_answer", True),
        ("lh_graph_lookup", "plan", True, "awaiting_plan_confirmation", True),
        ("lh_graph_lookup", "teach", True, "awaiting_teach_answer", True),
        # lh_pause_session
        ("lh_pause_session", None, False, None, False),
        ("lh_pause_session", "probe", False, None, True),
        ("lh_pause_session", "plan", True, None, True),
        ("lh_pause_session", "teach", True, "awaiting_teach_answer", True),
        # lh_probe_question
        ("lh_probe_question", None, False, None, False),
        ("lh_probe_question", "probe", False, None, True),
        ("lh_probe_question", "probe", False, "awaiting_probe_answer", False),
        ("lh_probe_question", "plan", True, None, False),
        ("lh_probe_question", "teach", True, None, False),
        # lh_probe_done
        ("lh_probe_done", None, False, None, False),
        ("lh_probe_done", "probe", False, None, True),
        ("lh_probe_done", "probe", False, "awaiting_probe_answer", False),
        ("lh_probe_done", "plan", True, None, False),
        ("lh_probe_done", "teach", True, None, False),
        # lh_plan_init
        ("lh_plan_init", None, False, None, False),
        ("lh_plan_init", "probe", False, None, False),
        ("lh_plan_init", "plan", False, None, True),
        ("lh_plan_init", "plan", True, "awaiting_plan_confirmation", True),
        ("lh_plan_init", "teach", True, None, True),
        ("lh_plan_init", "teach", True, "awaiting_teach_answer", True),
        # lh_teach_question
        ("lh_teach_question", None, False, None, False),
        ("lh_teach_question", "probe", False, None, False),
        ("lh_teach_question", "plan", False, None, False),
        ("lh_teach_question", "plan", True, "awaiting_plan_confirmation", False),
        ("lh_teach_question", "plan", True, "awaiting_probe_answer", False),
        ("lh_teach_question", "plan", True, None, True),
        ("lh_teach_question", "teach", False, None, False),
        ("lh_teach_question", "teach", True, None, True),
        ("lh_teach_question", "teach", True, "awaiting_teach_answer", False),
        # lh_complete_session
        ("lh_complete_session", None, False, None, False),
        ("lh_complete_session", "probe", False, None, False),
        ("lh_complete_session", "plan", True, None, False),
        ("lh_complete_session", "teach", True, None, True),
        ("lh_complete_session", "teach", True, "awaiting_teach_answer", False),
        # Unknown lh_* tool fails closed
        ("lh_nonexistent", "teach", True, None, False),
    ],
)
def test_enforcement_matrix(
    tool_name: str,
    phase: Phase | None,
    has_tree: bool,
    turn_gate: str | None,
    expected_allowed: bool,
) -> None:
    decision = evaluate_tool_gate(
        tool_name=tool_name,
        phase=phase,
        has_tree=has_tree,
        turn_gate=turn_gate,
    )
    assert isinstance(decision, GateDecision)
    assert decision.allowed is expected_allowed
    if expected_allowed:
        assert decision.block_message is None
    else:
        assert decision.block_message
        assert len(decision.block_message) > 10


@pytest.mark.parametrize("tool_name", ["web_search", "read_file", "terminal", "memory", "todo"])
@pytest.mark.parametrize("phase", [None, "probe", "plan", "teach"])
def test_non_lh_tools_always_allowed(tool_name: str, phase: Phase | None) -> None:
    decision = evaluate_tool_gate(
        tool_name=tool_name,
        phase=phase,
        has_tree=False,
        turn_gate="awaiting_teach_answer",
    )
    assert decision.allowed is True
    assert decision.block_message is None


def test_lh_tools_constant_has_exact_nine_tools() -> None:
    assert len(LH_TOOLS) == 9


def test_validate_teach_node_id() -> None:
    ok = validate_teach_node_id("chain-rule", ["base-truth", "chain-rule"])
    assert ok.allowed is True

    empty = validate_teach_node_id("", ["base-truth"])
    assert empty.allowed is False
    assert empty.block_message is not None and "base-truth" in empty.block_message

    unknown = validate_teach_node_id("missing-node", ["base-truth", "chain-rule"])
    assert unknown.allowed is False
    assert unknown.block_message is not None
    assert "missing-node" in unknown.block_message
    assert "base-truth" in unknown.block_message


def test_next_phase_after_tool() -> None:
    assert next_phase_after_tool(None, "lh_start_session") == "probe"
    assert next_phase_after_tool("probe", "lh_probe_done") == "plan"
    assert next_phase_after_tool("plan", "lh_teach_question") == "teach"
    assert next_phase_after_tool("teach", "lh_teach_question") == "teach"
    assert next_phase_after_tool("teach", "lh_plan_init") == "teach"
