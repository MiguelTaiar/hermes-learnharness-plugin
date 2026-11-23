"""Pure phase state machine and pre_tool_call enforcement matrix for LearnHarness."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

Phase = Literal["probe", "plan", "teach"]
TurnGate = Literal[
    "awaiting_probe_answer",
    "awaiting_plan_confirmation",
    "awaiting_teach_answer",
]

LH_TOOLS: frozenset[str] = frozenset(
    {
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
)


@dataclass(frozen=True, slots=True)
class GateDecision:
    """Result of evaluating a tool call against the current lesson phase and turn gate."""

    allowed: bool
    block_message: str | None = None


def evaluate_tool_gate(
    *,
    tool_name: str,
    phase: Phase | None,
    has_tree: bool,
    turn_gate: str | None,
) -> GateDecision:
    """Pure pre_tool_call policy for lh_* tools; non-lh tools are always allowed."""
    if not tool_name.startswith("lh_"):
        return GateDecision(allowed=True)

    if tool_name not in LH_TOOLS:
        return GateDecision(
            allowed=False,
            block_message=(
                f"Unknown LearnHarness tool '{tool_name}'. Valid LearnHarness tools: "
                f"{', '.join(sorted(LH_TOOLS))}."
            ),
        )

    if tool_name in ("lh_start_session", "lh_resume_session", "lh_graph_lookup"):
        return GateDecision(allowed=True)

    if tool_name == "lh_pause_session":
        if phase is None:
            return GateDecision(
                allowed=False,
                block_message=(
                    "Cannot pause: no active LearnHarness lesson in this session. "
                    "Start one with lh_start_session or /learn <topic>."
                ),
            )
        return GateDecision(allowed=True)

    if tool_name == "lh_probe_question":
        if phase is None:
            return GateDecision(
                allowed=False,
                block_message=(
                    "Cannot pose a probe question: no active LearnHarness lesson. "
                    "Call lh_start_session or lh_resume_session first."
                ),
            )
        if phase != "probe":
            next_hint = (
                "lh_plan_init or lh_teach_question"
                if phase == "plan"
                else "lh_teach_question, lh_plan_init, or lh_complete_session"
            )
            return GateDecision(
                allowed=False,
                block_message=(
                    f"Cannot call lh_probe_question in '{phase}' phase. "
                    f"Valid next tools in '{phase}': {next_hint}."
                ),
            )
        if turn_gate is not None:
            return GateDecision(
                allowed=False,
                block_message=(
                    "Cannot call lh_probe_question again this turn: a probe question is already "
                    "pending. End your turn and wait for the learner's reply."
                ),
            )
        return GateDecision(allowed=True)

    if tool_name == "lh_probe_done":
        if phase is None:
            return GateDecision(
                allowed=False,
                block_message=(
                    "Cannot finish probing: no active LearnHarness lesson. "
                    "Call lh_start_session or lh_resume_session first."
                ),
            )
        if phase != "probe":
            next_hint = (
                "lh_plan_init or lh_teach_question"
                if phase == "plan"
                else "lh_teach_question, lh_plan_init, or lh_complete_session"
            )
            return GateDecision(
                allowed=False,
                block_message=(
                    f"Cannot call lh_probe_done in '{phase}' phase. "
                    f"Valid next tools in '{phase}': {next_hint}."
                ),
            )
        if turn_gate is not None:
            return GateDecision(
                allowed=False,
                block_message=(
                    "Cannot call lh_probe_done on the same turn a probe question was posed. "
                    "End your turn and wait for the learner's reply first."
                ),
            )
        return GateDecision(allowed=True)

    if tool_name == "lh_plan_init":
        if phase is None:
            return GateDecision(
                allowed=False,
                block_message=(
                    "Cannot initialize a plan: no active LearnHarness lesson. "
                    "Call lh_start_session or lh_resume_session first."
                ),
            )
        if phase == "probe":
            return GateDecision(
                allowed=False,
                block_message=(
                    "Cannot call lh_plan_init in 'probe' phase: finish probing with "
                    "lh_probe_done before authoring a lesson plan."
                ),
            )
        return GateDecision(allowed=True)

    if tool_name == "lh_teach_question":
        if phase is None:
            return GateDecision(
                allowed=False,
                block_message=(
                    "Cannot call lh_teach_question: no active LearnHarness lesson. "
                    "Call lh_start_session or lh_resume_session first."
                ),
            )
        if phase == "probe":
            return GateDecision(
                allowed=False,
                block_message=(
                    "Cannot call lh_teach_question in 'probe' phase: conclude probing with "
                    "lh_probe_done and author a plan with lh_plan_init first."
                ),
            )
        if phase == "plan":
            if not has_tree:
                return GateDecision(
                    allowed=False,
                    block_message=(
                        "Cannot call lh_teach_question in 'plan' phase before a plan exists. "
                        "Author the Mermaid DAG first with lh_plan_init."
                    ),
                )
            if turn_gate == "awaiting_plan_confirmation":
                return GateDecision(
                    allowed=False,
                    block_message=(
                        "Cannot call lh_teach_question on the same turn lh_plan_init presented "
                        "the plan. End your turn so the learner can confirm or revise the plan."
                    ),
                )
            if turn_gate is not None:
                return GateDecision(
                    allowed=False,
                    block_message=(
                        f"Cannot call lh_teach_question in 'plan' phase while waiting "
                        f"({turn_gate}). End your turn for the learner's reply."
                    ),
                )
            return GateDecision(allowed=True)

        # phase == "teach"
        if not has_tree:
            return GateDecision(
                allowed=False,
                block_message=(
                    "Cannot call lh_teach_question in 'teach' phase without a plan tree. "
                    "Author or repair the plan first with lh_plan_init."
                ),
            )
        if turn_gate is not None:
            return GateDecision(
                allowed=False,
                block_message=(
                    "Cannot call lh_teach_question more than once per turn: one reasoning step "
                    "and one question per turn. End your turn and wait for the learner's reply."
                ),
            )
        return GateDecision(allowed=True)

    # tool_name == "lh_complete_session"
    if phase is None:
        return GateDecision(
            allowed=False,
            block_message=(
                "Cannot complete session: no active LearnHarness lesson. "
                "Call lh_start_session or lh_resume_session first."
            ),
        )
    if phase != "teach":
        valid_next = "lh_probe_question or lh_probe_done" if phase == "probe" else "lh_plan_init"
        return GateDecision(
            allowed=False,
            block_message=(
                f"Cannot call lh_complete_session in '{phase}' phase: a lesson can only be "
                f"completed during 'teach' phase. Valid next tool(s): {valid_next}."
            ),
        )
    if turn_gate is not None:
        return GateDecision(
            allowed=False,
            block_message=(
                "Cannot call lh_complete_session while a teaching question is pending this turn. "
                "End your turn and wait for the learner's reply first."
            ),
        )
    return GateDecision(allowed=True)


def validate_teach_node_id(node_id: Any, valid_node_ids: Sequence[str]) -> GateDecision:
    """Validate that a teach question targets a slug present in the active PlanTree."""
    valid_list = list(valid_node_ids)
    if not isinstance(node_id, str) or not node_id.strip():
        return GateDecision(
            allowed=False,
            block_message=(
                "lh_teach_question requires a non-empty `node_id` matching a plan node slug. "
                f"Valid node slugs: {', '.join(valid_list) or '(none)'}."
            ),
        )
    slug = node_id.strip()
    if slug not in valid_list:
        return GateDecision(
            allowed=False,
            block_message=(
                f"Unknown plan node_id '{slug}'. Choose an existing node slug or update the plan "
                f"with lh_plan_init. Valid node slugs: {', '.join(valid_list) or '(none)'}."
            ),
        )
    return GateDecision(allowed=True)


def next_phase_after_tool(current_phase: Phase | None, tool_name: str) -> Phase | None:
    """Return the resulting phase after a successful tool call."""
    if tool_name == "lh_start_session":
        return "probe"
    if tool_name == "lh_probe_done":
        return "plan"
    if tool_name == "lh_teach_question" and current_phase == "plan":
        return "teach"
    return current_phase
