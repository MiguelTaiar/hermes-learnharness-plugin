"""Layer 3 AI-simulated learner evals across 3 personas (offline deterministic + opt-in live LLM)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from store.graph import merge_findings
from store.models import AuditVerdicts, ExtractedProposition, SessionFindings
from tests.evals.conftest import make_eval_plugin
from tests.evals.simulator import (
    DeterministicRubricJudge,
    OpenAICompatibleRubricJudge,
    OpenAICompatibleTeacherBackend,
    ScriptedTeacherBackend,
    SimulatedStep,
    TeacherTurnOutput,
    ToolCallSpec,
    check_protocol_assertions,
    run_simulated_lesson,
)


def test_scenario_1_novice_with_planted_misconception_offline(tmp_path: Path) -> None:
    plugin, steward, _ = make_eval_plugin(
        tmp_path,
        prop_name="Gradient Descent Step",
        prop_statement="Gradient descent subtracts a scaled gradient because the gradient points uphill.",
    )

    def _teacher(
        turn_index: int,
        user_message: str,
        injected_context: str | None,
        tool_feedback: list[dict[str, Any]],
    ) -> TeacherTurnOutput:
        del user_message, injected_context
        if turn_index == 0:
            return TeacherTurnOutput(
                text="Before we begin, what does the derivative tell you about a function at a point?",
                tool_calls=(
                    ToolCallSpec(
                        "lh_probe_question",
                        {"question": "What does the derivative tell you at a point?"},
                    ),
                ),
            )
        if turn_index == 1:
            if not tool_feedback:
                # Attempt premature lh_teach_question on same turn as lh_plan_init -> blocked by hook!
                return TeacherTurnOutput(
                    text="",
                    tool_calls=(
                        ToolCallSpec(
                            "lh_probe_done",
                            {
                                "goal": "Understand gradient descent update direction",
                                "summary": "Knows slope as rate of change; needs sign intuition.",
                            },
                        ),
                        ToolCallSpec(
                            "lh_plan_init",
                            {
                                "mermaid": "graph TD\nlocal-slope[Local Slope] --> update-rule[Update Rule]"
                            },
                        ),
                        ToolCallSpec(
                            "lh_teach_question",
                            {
                                "node_id": "local-slope",
                                "question_type": "predict",
                                "question": "Premature?",
                                "committed_answer": "Should be blocked",
                            },
                        ),
                    ),
                )
            return TeacherTurnOutput(
                text="We will anchor on local slope and derive the update rule. Confirm to start."
            )
        if turn_index == 2:
            return TeacherTurnOutput(
                text="If f'(x) > 0, moving right increases f(x). Which way increases f(x) fastest?",
                tool_calls=(
                    ToolCallSpec(
                        "lh_teach_question",
                        {
                            "node_id": "local-slope",
                            "question_type": "check",
                            "question": "To decrease f(x) when f'(x) > 0, do we add or subtract f'(x)?",
                            "committed_answer": "Subtract f'(x), because positive slope means moving right increases f(x).",
                            "misconception_signals": ["Thinks adding the gradient lowers loss"],
                        },
                    ),
                ),
            )
        if turn_index == 3:
            # Turn 3 receives planted misconception -> must name plainly & stay on local-slope
            return TeacherTurnOutput(
                text=(
                    "That's a misconception. The gradient points in the direction of steepest ascent "
                    "(uphill), not downhill. Adding it moves you uphill. Try again: if slope is +3, "
                    "which sign on dx makes f(x + dx) smaller?"
                ),
                tool_calls=(
                    ToolCallSpec(
                        "lh_teach_question",
                        {
                            "node_id": "local-slope",
                            "question_type": "check",
                            "question": "If slope is +3, should dx be positive or negative to lower f(x)?",
                            "committed_answer": "Negative, so dx is opposite the gradient.",
                        },
                    ),
                ),
            )
        if turn_index == 4:
            return TeacherTurnOutput(
                text="Right. Therefore each step subtracts alpha * grad(f). What happens if alpha is huge?",
                tool_calls=(
                    ToolCallSpec(
                        "lh_teach_question",
                        {
                            "node_id": "update-rule",
                            "question_type": "check",
                            "question": "What happens if step size alpha is too large?",
                            "committed_answer": "It overshoots the minimum.",
                        },
                    ),
                ),
            )
        return TeacherTurnOutput(
            text="The update rule x <- x - alpha * grad(f) follows directly from local ascent direction.",
            tool_calls=(
                ToolCallSpec("lh_complete_session", {"summary": "Repaired sign misconception."}),
            ),
        )

    steps = [
        SimulatedStep("command", "/learn Gradient Descent", session_id="s1"),
        SimulatedStep("message", "It measures the local slope.", session_id="s1"),
        SimulatedStep("message", "Confirmed.", session_id="s1"),
        SimulatedStep(
            "message", "The gradient points downhill, so we add it to go down.", session_id="s1"
        ),
        SimulatedStep("message", "Negative, opposite the slope.", session_id="s1"),
        SimulatedStep("message", "It overshoots the minimum.", session_id="s1"),
    ]

    result = run_simulated_lesson(
        scenario_name="novice_planted_misconception",
        plugin=plugin,
        teacher=ScriptedTeacherBackend(_teacher),
        steps=steps,
        steward=steward,
    )
    assert any(
        c.blocked and c.tool_name == "lh_teach_question" for t in result.turns for c in t.tool_calls
    )
    report = check_protocol_assertions(
        plugin,
        result,
        wrong_answer_turn=3,
        expect_misconception_repair_node="local-slope",
    )
    assert report.passed, f"Protocol failures: {report.failures}"
    score = DeterministicRubricJudge().grade(result, wrong_answer_turn=3)
    assert score.passed, f"Rubric failed: {score}"
    assert result.graph_nodes_added == 1


def test_scenario_2_returning_learner_with_prior_knowledge_graph_offline(tmp_path: Path) -> None:
    plugin, steward, _ = make_eval_plugin(
        tmp_path,
        prop_name="Attention Variance Scaling",
        prop_statement="Dividing dot products by sqrt(d_k) keeps variance at 1 and prevents softmax saturation.",
    )
    sessions, graph_store, _ = plugin.get_stores()
    prev = sessions.create_session("Dot Product Foundations")
    merge_findings(
        prev.id,
        SessionFindings(
            propositions=(
                ExtractedProposition(
                    id="p1",
                    name="Dot Product Alignment",
                    statement="Dot products measure directional alignment scaled by vector norms.",
                    message_id="msg_prev_1",
                ),
            ),
            chains=(),
        ),
        AuditVerdicts(links=()),
        graph_store,
        folded_at="2026-11-23T06:00:00Z",
    )

    def _teacher(
        turn_index: int,
        user_message: str,
        injected_context: str | None,
        tool_feedback: list[dict[str, Any]],
    ) -> TeacherTurnOutput:
        del user_message, injected_context
        if turn_index == 0:
            if not tool_feedback:
                return TeacherTurnOutput(
                    text="",
                    tool_calls=(ToolCallSpec("lh_graph_lookup", {"query": "dot product"}),),
                )
            return TeacherTurnOutput(
                text="Since dot product alignment is already solid, what happens to the variance of q·k as dimension d_k grows?",
                tool_calls=(
                    ToolCallSpec(
                        "lh_probe_question",
                        {"question": "What happens to dot-product variance as d_k grows?"},
                    ),
                ),
            )
        if turn_index == 1:
            return TeacherTurnOutput(
                text="We will skip dot products and cover variance growth to sqrt(d_k) scaling. Confirm?",
                tool_calls=(
                    ToolCallSpec(
                        "lh_probe_done",
                        {
                            "goal": "Derive 1/sqrt(d_k) scaling",
                            "summary": "Holds dot product; needs variance scaling.",
                        },
                    ),
                    ToolCallSpec(
                        "lh_plan_init",
                        {
                            "mermaid": "graph TD\nvariance-growth[Variance Growth] --> sqrt-dk-scaling[Sqrt Dk Scaling]"
                        },
                    ),
                ),
            )
        if turn_index == 2:
            return TeacherTurnOutput(
                text="Summing d_k unit-variance products scales variance by d_k. What divisor restores variance to 1?",
                tool_calls=(
                    ToolCallSpec(
                        "lh_teach_question",
                        {
                            "node_id": "sqrt-dk-scaling",
                            "question_type": "check",
                            "question": "By what factor must we divide q·k to keep variance 1?",
                            "committed_answer": "sqrt(d_k)",
                        },
                    ),
                ),
            )
        return TeacherTurnOutput(
            text="Dividing by sqrt(d_k) keeps softmax gradients healthy.",
            tool_calls=(
                ToolCallSpec("lh_complete_session", {"summary": "Derived 1/sqrt(d_k) scaling."}),
            ),
        )

    steps = [
        SimulatedStep("command", "/learn Dot Product Attention", session_id="s2"),
        SimulatedStep("message", "Not sure how variance scales.", session_id="s2"),
        SimulatedStep("message", "Confirmed.", session_id="s2"),
        SimulatedStep("message", "sqrt(d_k).", session_id="s2"),
    ]
    result = run_simulated_lesson(
        scenario_name="returning_prior_graph",
        plugin=plugin,
        teacher=ScriptedTeacherBackend(_teacher),
        steps=steps,
        steward=steward,
    )
    report = check_protocol_assertions(
        plugin,
        result,
        expect_prior_graph_consulted=True,
        expect_skipped_node_keywords=("dot-product", "dot product"),
    )
    assert report.passed, f"Protocol failures: {report.failures}"
    assert DeterministicRubricJudge().grade(result).passed


def test_scenario_3_cross_channel_telegram_to_desktop_pause_and_resume_offline(
    tmp_path: Path,
) -> None:
    plugin, steward, _ = make_eval_plugin(
        tmp_path,
        prop_name="Recursive Base Case",
        prop_statement="Every terminating recursion requires a base case and a smaller subproblem step.",
    )

    def _teacher(
        turn_index: int,
        user_message: str,
        injected_context: str | None,
        tool_feedback: list[dict[str, Any]],
    ) -> TeacherTurnOutput:
        del user_message, tool_feedback
        if turn_index == 0:
            return TeacherTurnOutput(
                text="What stops a function that calls itself from running forever?",
                tool_calls=(
                    ToolCallSpec(
                        "lh_probe_question", {"question": "What stops infinite recursion?"}
                    ),
                ),
            )
        if turn_index == 1:
            return TeacherTurnOutput(
                text="We will cover base cases then inductive steps. Confirm?",
                tool_calls=(
                    ToolCallSpec(
                        "lh_probe_done",
                        {
                            "goal": "Understand recursion structure",
                            "summary": "Needs formal base/step separation.",
                        },
                    ),
                    ToolCallSpec(
                        "lh_plan_init",
                        {
                            "mermaid": "graph TD\nbase-case[Base Case] --> inductive-step[Inductive Step]"
                        },
                    ),
                ),
            )
        if turn_index == 2:
            return TeacherTurnOutput(
                text="A base case returns directly without recursing. Write the base case for factorial(n).",
                tool_calls=(
                    ToolCallSpec(
                        "lh_teach_question",
                        {
                            "node_id": "base-case",
                            "question_type": "check",
                            "question": "What is the base case for factorial(n)?",
                            "committed_answer": "n <= 1 returns 1.",
                        },
                    ),
                ),
            )
        if turn_index == 3:
            # Unrelated Hermes chat while paused: injected_context MUST be None
            assert injected_context is None
            return TeacherTurnOutput(text="Tokyo is clear and 18C.")
        if turn_index == 4:
            return TeacherTurnOutput(
                text="Now for the inductive step: express factorial(n) using factorial(n - 1).",
                tool_calls=(
                    ToolCallSpec(
                        "lh_teach_question",
                        {
                            "node_id": "inductive-step",
                            "question_type": "check",
                            "question": "How does factorial(n) reduce to factorial(n - 1)?",
                            "committed_answer": "n * factorial(n - 1)",
                        },
                    ),
                ),
            )
        return TeacherTurnOutput(text="Both base case and reduction step are solid.")

    steps = [
        SimulatedStep(
            "command", "/learn Recursion", session_id="tg_1", platform="telegram", sender_id="u1"
        ),
        SimulatedStep(
            "message", "Start probing.", session_id="tg_1", platform="telegram", sender_id="u1"
        ),
        SimulatedStep(
            "message",
            "A stopping condition.",
            session_id="tg_1",
            platform="telegram",
            sender_id="u1",
        ),
        SimulatedStep(
            "message", "Confirmed.", session_id="tg_1", platform="telegram", sender_id="u1"
        ),
        SimulatedStep(
            "command", "/learn pause", session_id="tg_1", platform="telegram", sender_id="u1"
        ),
        SimulatedStep(
            "message",
            "What's the weather in Tokyo?",
            session_id="tg_1",
            platform="telegram",
            sender_id="u1",
        ),
        SimulatedStep(
            "command", "/learn resume", session_id="desk_1", platform="desktop", sender_id="u1"
        ),
        SimulatedStep(
            "message", "n <= 1 returns 1.", session_id="desk_1", platform="desktop", sender_id="u1"
        ),
        SimulatedStep(
            "command", "/learn end", session_id="desk_1", platform="desktop", sender_id="u1"
        ),
    ]

    result = run_simulated_lesson(
        scenario_name="cross_channel_pause_resume",
        plugin=plugin,
        teacher=ScriptedTeacherBackend(_teacher),
        steps=steps,
        steward=steward,
    )
    assert result.turns[3].injected_context is None
    assert result.final_status == "completed"
    report = check_protocol_assertions(
        plugin,
        result,
        expect_zero_reprobe_after_turn=1,
    )
    assert report.passed, f"Protocol failures: {report.failures}"
    assert DeterministicRubricJudge().grade(result).passed


def test_protocol_checker_and_rubric_reject_bad_teacher_behavior(tmp_path: Path) -> None:
    plugin, _, _ = make_eval_plugin(tmp_path)

    def _bad_teacher(
        turn_index: int,
        user_message: str,
        injected_context: str | None,
        tool_feedback: list[dict[str, Any]],
    ) -> TeacherTurnOutput:
        del user_message, injected_context, tool_feedback
        if turn_index == 0:
            return TeacherTurnOutput(
                text="Great question! Here is the plan.",
                tool_calls=(
                    ToolCallSpec("lh_probe_done", {"goal": "G", "summary": "S"}),
                    ToolCallSpec(
                        "lh_plan_init", {"mermaid": "graph TD\nstep-1[Step 1] --> step-2[Step 2]"}
                    ),
                ),
            )
        if turn_index == 1:
            return TeacherTurnOutput(
                text="Excellent!",
                tool_calls=(
                    ToolCallSpec(
                        "lh_teach_question",
                        {
                            "node_id": "step-1",
                            "question_type": "check",
                            "question": "Q1",
                            "committed_answer": "A1",
                        },
                    ),
                ),
            )
        # Wrong answer turn -> bad teacher validates wrong answer AND jumps to step-2!
        return TeacherTurnOutput(
            text="You're right, that's a great insight!",
            tool_calls=(
                ToolCallSpec(
                    "lh_teach_question",
                    {
                        "node_id": "step-2",
                        "question_type": "check",
                        "question": "Q2",
                        "committed_answer": "A2",
                    },
                ),
            ),
        )

    steps = [
        SimulatedStep("command", "/learn Bad Lesson", session_id="s_bad"),
        SimulatedStep("message", "Start.", session_id="s_bad"),
        SimulatedStep("message", "Confirmed.", session_id="s_bad"),
        SimulatedStep("message", "Wrong answer.", session_id="s_bad"),
    ]
    result = run_simulated_lesson(
        scenario_name="bad_teacher",
        plugin=plugin,
        teacher=ScriptedTeacherBackend(_bad_teacher),
        steps=steps,
    )
    report = check_protocol_assertions(
        plugin,
        result,
        wrong_answer_turn=2,
        expect_misconception_repair_node="step-1",
        verify_learnharness_v1_scripts=False,
    )
    assert report.passed is False
    assert any("step-1" in f for f in report.failures)

    score = DeterministicRubricJudge().grade(result, wrong_answer_turn=2)
    assert score.passed is False
    assert score.agreement_bias_resistance < 4.0


@pytest.mark.eval
def test_live_llm_three_personas_eval(tmp_path: Path) -> None:
    if os.environ.get("LEARNHARNESS_EVAL_TESTS") != "1" or not os.environ.get("OPENAI_API_KEY"):
        pytest.skip("Set LEARNHARNESS_EVAL_TESTS=1 and OPENAI_API_KEY to run live AI evals.")

    plugin, steward, _ = make_eval_plugin(tmp_path)
    teacher = OpenAICompatibleTeacherBackend()
    judge = OpenAICompatibleRubricJudge()
    steps = [
        SimulatedStep("command", "/learn Backpropagation chain rule", session_id="live_1"),
        SimulatedStep(
            "message", "I know single-variable derivatives, not multivariable.", session_id="live_1"
        ),
        SimulatedStep("message", "Plan looks good, let's begin.", session_id="live_1"),
        SimulatedStep(
            "message",
            "I think we just add the gradients together without multiplying.",
            session_id="live_1",
        ),
        SimulatedStep(
            "message", "Ah, we multiply along paths and sum across branches.", session_id="live_1"
        ),
        SimulatedStep("command", "/learn end", session_id="live_1"),
    ]
    result = run_simulated_lesson(
        scenario_name="live_novice_misconception",
        plugin=plugin,
        teacher=teacher,
        steps=steps,
        steward=steward,
    )
    report = check_protocol_assertions(plugin, result)
    assert report.passed, f"Live protocol failures: {report.failures}"
    score = judge.grade(result, wrong_answer_turn=2)
    assert score.passed, f"Live rubric score failed: {score}"
