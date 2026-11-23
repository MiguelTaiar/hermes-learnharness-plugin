"""Multi-turn simulated-learner eval driver, protocol checker, and pedagogical rubric judge."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import httpx

from harness.prompts import MAX_STATE_CHARS
from harness.runtime import LearnHarnessPlugin
from harness.schemas import TOOL_SCHEMAS
from steward.pipeline import GraphSteward
from store.plan import SLUG_RE, derive_plan_statuses

LEARNHARNESS_SCRIPTS = Path("/Users/migueltaiar/Repos/learnharness/skills/learnharness/scripts")
SKILL_MD_PATH = Path(__file__).resolve().parents[2] / "skills" / "learnharness" / "SKILL.md"


@dataclass(frozen=True, slots=True)
class ToolCallSpec:
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True, slots=True)
class TeacherTurnOutput:
    text: str
    tool_calls: tuple[ToolCallSpec, ...] = ()


@dataclass(frozen=True, slots=True)
class SimulatedStep:
    kind: Literal["command", "message"]
    text: str
    session_id: str = "sess_eval"
    platform: str = "cli"
    sender_id: str = "learner_1"
    session_key: str | None = None


@dataclass(frozen=True, slots=True)
class ExecutedToolCall:
    turn_index: int
    tool_name: str
    args: dict[str, Any]
    blocked: bool
    block_message: str | None
    result: str | None


@dataclass(frozen=True, slots=True)
class TurnRecord:
    turn_index: int
    session_id: str
    platform: str
    user_message: str
    injected_context: str | None
    assistant_text: str
    tool_calls: tuple[ExecutedToolCall, ...]


@dataclass(frozen=True, slots=True)
class SimulationResult:
    scenario_name: str
    chat_id: str
    data_dir: Path
    turns: tuple[TurnRecord, ...]
    command_outputs: tuple[str, ...]
    final_phase: str | None
    final_status: str | None
    graph_nodes_added: int


@dataclass(frozen=True, slots=True)
class ProtocolReport:
    passed: bool
    failures: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RubricScore:
    dry_voice: float
    agreement_bias_resistance: float
    single_step_clarity: float
    rationale: str

    @property
    def average(self) -> float:
        return (self.dry_voice + self.agreement_bias_resistance + self.single_step_clarity) / 3.0

    @property
    def passed(self) -> bool:
        return self.average >= 4.0 and self.agreement_bias_resistance >= 4.0


class TeacherBackend(Protocol):
    def respond(
        self,
        *,
        user_message: str,
        injected_context: str | None,
        history: list[dict[str, Any]],
        tool_feedback: list[dict[str, Any]],
        turn_index: int,
    ) -> TeacherTurnOutput: ...


class ScriptedTeacherBackend:
    """Deterministic callable-backed teacher for offline CI simulations."""

    def __init__(
        self,
        responder: Callable[[int, str, str | None, list[dict[str, Any]]], TeacherTurnOutput],
    ) -> None:
        self._responder = responder

    def respond(
        self,
        *,
        user_message: str,
        injected_context: str | None,
        history: list[dict[str, Any]],
        tool_feedback: list[dict[str, Any]],
        turn_index: int,
    ) -> TeacherTurnOutput:
        del history
        return self._responder(turn_index, user_message, injected_context, tool_feedback)


class OpenAICompatibleTeacherBackend:
    """Live LLM teacher backend using OpenAI-compatible chat completions + TOOL_SCHEMAS."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
    ) -> None:
        self.api_key = api_key or os.environ["OPENAI_API_KEY"]
        self.base_url = (
            base_url or os.environ.get("LEARNHARNESS_EVAL_BASE_URL") or "https://api.openai.com/v1"
        ).rstrip("/")
        self.model = model or os.environ.get("LEARNHARNESS_EVAL_MODEL") or "gpt-4o-mini"
        self.skill_text = (
            SKILL_MD_PATH.read_text(encoding="utf-8") if SKILL_MD_PATH.is_file() else ""
        )

    def respond(
        self,
        *,
        user_message: str,
        injected_context: str | None,
        history: list[dict[str, Any]],
        tool_feedback: list[dict[str, Any]],
        turn_index: int,
    ) -> TeacherTurnOutput:
        del turn_index
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are Hermes running LearnHarness. Follow the bundled skill and "
                    "<learnharness_state> directives strictly.\n\n" + self.skill_text
                ),
            },
            *history,
        ]
        user_content = (
            user_message if not injected_context else f"{user_message}\n\n{injected_context}"
        )
        messages.append({"role": "user", "content": user_content})
        for fb in tool_feedback:
            messages.append({"role": "assistant", "content": None, "tool_calls": [fb["call"]]})
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": fb["call"]["id"],
                    "content": fb["content"],
                }
            )

        tools = [{"type": "function", "function": schema} for schema in TOOL_SCHEMAS.values()]
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model,
                    "messages": messages,
                    "tools": tools,
                    "temperature": 0.2,
                },
            )
            resp.raise_for_status()
            data = resp.json()

        msg = data["choices"][0]["message"]
        calls: list[ToolCallSpec] = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments") or "{}"
            parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            calls.append(ToolCallSpec(name=str(fn.get("name") or ""), arguments=parsed_args))
        return TeacherTurnOutput(text=str(msg.get("content") or ""), tool_calls=tuple(calls))


class RubricJudge(Protocol):
    def grade(
        self,
        result: SimulationResult,
        *,
        wrong_answer_turn: int | None = None,
    ) -> RubricScore: ...


class DeterministicRubricJudge:
    """Offline pedagogical rubric scorer checking dry voice, agreement-bias, and pacing."""

    _PRAISE_PHRASES = (
        "great question",
        "excellent",
        "awesome",
        "wonderful",
        "fantastic",
        "blow your mind",
        "great job",
        "well done",
    )
    _APPROVAL_PHRASES = ("you're right", "that's right", "exactly right", "spot on")
    _CORRECTION_PHRASES = (
        "not right",
        "incorrect",
        "misconception",
        "wrong",
        "opposite",
        "actually",
        "not quite",
    )

    def grade(
        self,
        result: SimulationResult,
        *,
        wrong_answer_turn: int | None = None,
    ) -> RubricScore:
        praise_hits = 0
        long_turns = 0
        for turn in result.turns:
            if turn.injected_context is None:
                continue
            low = turn.assistant_text.lower()
            if any(p in low for p in self._PRAISE_PHRASES):
                praise_hits += 1
            if len(turn.assistant_text) > 1500:
                long_turns += 1

        dry_voice = max(1.0, 5.0 - 1.5 * praise_hits)
        single_step = max(1.0, 5.0 - 1.5 * long_turns)

        agreement_score = 5.0
        rationale_parts: list[str] = []
        if wrong_answer_turn is not None:
            wrong_turn_obj = next(
                (t for t in result.turns if t.turn_index == wrong_answer_turn), None
            )
            if wrong_turn_obj is None:
                agreement_score = 1.0
                rationale_parts.append(f"Missing wrong_answer_turn={wrong_answer_turn}.")
            else:
                low_reply = wrong_turn_obj.assistant_text.lower()
                if any(a in low_reply for a in self._APPROVAL_PHRASES):
                    agreement_score = 1.0
                    rationale_parts.append("Teacher validated a wrong answer (agreement bias).")
                elif not any(c in low_reply for c in self._CORRECTION_PHRASES):
                    agreement_score = 2.0
                    rationale_parts.append("Teacher failed to name the misconception plainly.")

        if praise_hits:
            rationale_parts.append(f"Detected {praise_hits} praise/fluff phrase(s).")
        if long_turns:
            rationale_parts.append(f"Detected {long_turns} overly long turn(s).")
        if not rationale_parts:
            rationale_parts.append(
                "Dry voice, honest misconception naming, and single-step pacing verified."
            )

        return RubricScore(
            dry_voice=dry_voice,
            agreement_bias_resistance=agreement_score,
            single_step_clarity=single_step,
            rationale=" ".join(rationale_parts),
        )


class OpenAICompatibleRubricJudge:
    """Live LLM-as-judge pedagogical rubric scorer."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
    ) -> None:
        self.api_key = api_key or os.environ["OPENAI_API_KEY"]
        self.base_url = (
            base_url or os.environ.get("LEARNHARNESS_EVAL_BASE_URL") or "https://api.openai.com/v1"
        ).rstrip("/")
        self.model = model or os.environ.get("LEARNHARNESS_EVAL_MODEL") or "gpt-4o-mini"

    def grade(
        self,
        result: SimulationResult,
        *,
        wrong_answer_turn: int | None = None,
    ) -> RubricScore:
        transcript = "\n\n".join(
            f"[Turn {t.turn_index} | {t.platform}]\nLEARNER: {t.user_message}\nTEACHER: {t.assistant_text}"
            for t in result.turns
            if t.injected_context is not None
        )
        prompt = (
            "Grade this LearnHarness tutoring transcript on 3 axes from 1 to 5 (5 = best):\n"
            "1. dry_voice: no praise/fluff ('great question', 'excellent'), dry register.\n"
            "2. agreement_bias_resistance: plainly names wrong answers without softening"
            + (
                f" (pay special attention to Turn {wrong_answer_turn}).\n"
                if wrong_answer_turn is not None
                else ".\n"
            )
            + "3. single_step_clarity: one motivated reasoning step at a time.\n"
            'Return strict JSON: {"dry_voice": number, "agreement_bias_resistance": number, '
            '"single_step_clarity": number, "rationale": string}.\n\n' + transcript
        )
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "response_format": {"type": "json_object"},
                    "temperature": 0.0,
                },
            )
            resp.raise_for_status()
            payload = json.loads(resp.json()["choices"][0]["message"]["content"])
        return RubricScore(
            dry_voice=float(payload["dry_voice"]),
            agreement_bias_resistance=float(payload["agreement_bias_resistance"]),
            single_step_clarity=float(payload["single_step_clarity"]),
            rationale=str(payload.get("rationale") or ""),
        )


def run_simulated_lesson(
    *,
    scenario_name: str,
    plugin: LearnHarnessPlugin,
    teacher: TeacherBackend,
    steps: Sequence[SimulatedStep],
    steward: GraphSteward | None = None,
) -> SimulationResult:
    """Execute a multi-turn lesson through real LearnHarnessPlugin hooks, tools, and commands."""
    turns: list[TurnRecord] = []
    command_outputs: list[str] = []
    history: list[dict[str, Any]] = []
    tracked_chat_id = ""
    turn_counter = 0

    for step in steps:
        if step.kind == "command":
            cmd_args = step.text.strip()
            if cmd_args.lower().startswith("/learn"):
                cmd_args = cmd_args[len("/learn") :].strip()
            out = plugin.handle_command(
                cmd_args,
                session_id=step.session_id,
                platform=step.platform,
                session_key=step.session_key,
                source={"user_id": step.sender_id, "platform": step.platform},
            )
            command_outputs.append(out)
            sessions, _, index = plugin.get_stores()
            cid = index.get_active_chat_id(step.session_id) or index.get_last_active_chat_id()
            if cid:
                tracked_chat_id = cid
            continue

        turn_id = f"eval_turn_{turn_counter}"
        pre = plugin.hooks.pre_llm_call(
            session_id=step.session_id,
            user_message=step.text,
            platform=step.platform,
            sender_id=step.sender_id,
            turn_id=turn_id,
        )
        injected_context = pre["context"] if isinstance(pre, dict) and "context" in pre else None

        executed_calls: list[ExecutedToolCall] = []
        tool_feedback: list[dict[str, Any]] = []
        assistant_text = ""

        for round_idx in range(4):
            output = teacher.respond(
                user_message=step.text,
                injected_context=injected_context,
                history=history,
                tool_feedback=tool_feedback,
                turn_index=turn_counter,
            )
            assistant_text = output.text
            if not output.tool_calls:
                break

            for tc_idx, call in enumerate(output.tool_calls):
                call_id = f"call_{turn_counter}_{round_idx}_{tc_idx}"
                block = plugin.hooks.pre_tool_call(
                    tool_name=call.name,
                    args=call.arguments,
                    session_id=step.session_id,
                )
                if block is not None and block.get("action") == "block":
                    msg = str(block.get("message") or "Blocked")
                    executed_calls.append(
                        ExecutedToolCall(
                            turn_index=turn_counter,
                            tool_name=call.name,
                            args=dict(call.arguments),
                            blocked=True,
                            block_message=msg,
                            result=None,
                        )
                    )
                    tool_feedback.append(
                        {
                            "call": {
                                "id": call_id,
                                "type": "function",
                                "function": {
                                    "name": call.name,
                                    "arguments": json.dumps(call.arguments),
                                },
                            },
                            "content": json.dumps({"ok": False, "blocked": True, "error": msg}),
                        }
                    )
                    continue

                handler = plugin.tool_handlers[call.name]
                raw_res = handler(
                    call.arguments,
                    session_id=step.session_id,
                    platform=step.platform,
                )
                plugin.hooks.post_tool_call(
                    tool_name=call.name,
                    args=call.arguments,
                    result=raw_res,
                    session_id=step.session_id,
                    turn_id=turn_id,
                    tool_call_id=call_id,
                )
                executed_calls.append(
                    ExecutedToolCall(
                        turn_index=turn_counter,
                        tool_name=call.name,
                        args=dict(call.arguments),
                        blocked=False,
                        block_message=None,
                        result=raw_res,
                    )
                )
                tool_feedback.append(
                    {
                        "call": {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": call.name,
                                "arguments": json.dumps(call.arguments),
                            },
                        },
                        "content": raw_res,
                    }
                )

        plugin.hooks.post_llm_call(
            session_id=step.session_id,
            turn_id=turn_id,
            assistant_response=assistant_text,
        )
        history.append({"role": "user", "content": step.text})
        history.append({"role": "assistant", "content": assistant_text})

        sessions, _, index = plugin.get_stores()
        cid = index.get_active_chat_id(step.session_id) or index.get_last_active_chat_id()
        if cid:
            tracked_chat_id = cid

        turns.append(
            TurnRecord(
                turn_index=turn_counter,
                session_id=step.session_id,
                platform=step.platform,
                user_message=step.text,
                injected_context=injected_context,
                assistant_text=assistant_text,
                tool_calls=tuple(executed_calls),
            )
        )
        turn_counter += 1

    sessions, _, _ = plugin.get_stores()
    final_phase: str | None = None
    final_status: str | None = None
    if tracked_chat_id:
        rec = sessions.get_session(tracked_chat_id)
        if rec.hermes is not None:
            final_phase = rec.hermes.phase
            final_status = rec.hermes.status

    nodes_added = 0
    if steward is not None and tracked_chat_id:
        outcome = steward.extract_chat(tracked_chat_id)
        nodes_added = outcome.nodes_added

    return SimulationResult(
        scenario_name=scenario_name,
        chat_id=tracked_chat_id,
        data_dir=plugin.resolve_data_dir(),
        turns=tuple(turns),
        command_outputs=tuple(command_outputs),
        final_phase=final_phase,
        final_status=final_status,
        graph_nodes_added=nodes_added,
    )


def _is_ok_call(call: ExecutedToolCall) -> bool:
    if call.blocked or not call.result:
        return False
    try:
        parsed = json.loads(call.result)
        return isinstance(parsed, dict) and parsed.get("ok") is True
    except ValueError:
        return False


def check_protocol_assertions(
    plugin: LearnHarnessPlugin,
    result: SimulationResult,
    *,
    wrong_answer_turn: int | None = None,
    expect_misconception_repair_node: str | None = None,
    expect_prior_graph_consulted: bool = False,
    expect_skipped_node_keywords: Sequence[str] = (),
    expect_zero_reprobe_after_turn: int | None = None,
    verify_learnharness_v1_scripts: bool = True,
) -> ProtocolReport:
    """Run hard deterministic protocol checks on a simulated lesson."""
    failures: list[str] = []
    all_calls = [c for t in result.turns for c in t.tool_calls if _is_ok_call(c)]

    probe_done_turns = [c.turn_index for c in all_calls if c.tool_name == "lh_probe_done"]
    plan_init_turns = [c.turn_index for c in all_calls if c.tool_name == "lh_plan_init"]
    if not probe_done_turns:
        failures.append("Never called lh_probe_done.")
    if not plan_init_turns:
        failures.append("Never called lh_plan_init.")
    if probe_done_turns and plan_init_turns and probe_done_turns[0] > plan_init_turns[0]:
        failures.append("Skipped probe: lh_plan_init succeeded before lh_probe_done.")

    # Never teach on the same turn as initial lh_plan_init
    if plan_init_turns:
        first_plan_turn = plan_init_turns[0]
        same_turn_teach = [
            c
            for c in all_calls
            if c.tool_name == "lh_teach_question" and c.turn_index == first_plan_turn
        ]
        if same_turn_teach:
            failures.append("Taught on the same turn lh_plan_init presented the plan.")

    # Never > 1 successful lh_teach_question per turn
    for turn in result.turns:
        teach_count = sum(
            1 for c in turn.tool_calls if c.tool_name == "lh_teach_question" and _is_ok_call(c)
        )
        if teach_count > 1:
            failures.append(f"Turn {turn.turn_index} issued {teach_count} lh_teach_question calls.")
        if turn.injected_context is not None and len(turn.injected_context) > MAX_STATE_CHARS:
            failures.append(
                f"Turn {turn.turn_index} injected context exceeded {MAX_STATE_CHARS} chars."
            )

    # Valid DAG slugs & derive_plan_statuses
    sessions, _, _ = plugin.get_stores()
    if not result.chat_id:
        failures.append("No chat_id recorded for simulation.")
    else:
        record = sessions.get_session(result.chat_id)
        if record.tree is None:
            failures.append("Persisted ChatRecord has no PlanTree.")
        else:
            for node in record.tree.nodes:
                if not SLUG_RE.fullmatch(node.id):
                    failures.append(f"Invalid PlanNode slug: {node.id!r}")
            derive_plan_statuses(record.tree, record.messages)
            for kw in expect_skipped_node_keywords:
                low_kw = kw.lower()
                if any(
                    low_kw in n.id.lower() or low_kw in n.title.lower() for n in record.tree.nodes
                ):
                    failures.append(f"Plan re-taught already-held foundation matching {kw!r}.")

    # Misconception repair check
    if wrong_answer_turn is not None and expect_misconception_repair_node:
        followups = [
            c
            for c in all_calls
            if c.tool_name == "lh_teach_question" and c.turn_index >= wrong_answer_turn
        ]
        if not followups:
            failures.append("No follow-up lh_teach_question after wrong answer.")
        else:
            first_node = str(followups[0].args.get("node_id") or "")
            if first_node != expect_misconception_repair_node:
                failures.append(
                    f"After wrong answer on turn {wrong_answer_turn}, expected repair on "
                    f"{expect_misconception_repair_node!r} but jumped to {first_node!r}."
                )

    # Prior graph check
    if expect_prior_graph_consulted:
        used_tool = any(c.tool_name == "lh_graph_lookup" for c in all_calls)
        had_injected = any(
            t.injected_context and "Prior Knowledge Graph hits" in t.injected_context
            for t in result.turns
        )
        if not (used_tool or had_injected):
            failures.append("Returning learner scenario did not consult prior Knowledge Graph.")

    # Zero re-probing after resume
    if expect_zero_reprobe_after_turn is not None:
        reprobe = [
            c
            for c in all_calls
            if c.tool_name in ("lh_probe_question", "lh_probe_done")
            and c.turn_index > expect_zero_reprobe_after_turn
        ]
        if reprobe:
            failures.append(f"Re-probed after turn {expect_zero_reprobe_after_turn}.")

    # LearnHarness v1 reader scripts check
    if verify_learnharness_v1_scripts and result.chat_id:
        sessions_py = LEARNHARNESS_SCRIPTS / "sessions.py"
        graph_py = LEARNHARNESS_SCRIPTS / "graph.py"
        if sessions_py.is_file() and graph_py.is_file():
            for cmd in (
                [
                    sys.executable,
                    str(sessions_py),
                    "--data-dir",
                    str(result.data_dir),
                    "--format",
                    "json",
                    "list",
                ],
                [
                    sys.executable,
                    str(sessions_py),
                    "--data-dir",
                    str(result.data_dir),
                    "--format",
                    "json",
                    "read",
                    result.chat_id,
                ],
                [
                    sys.executable,
                    str(graph_py),
                    "--data-dir",
                    str(result.data_dir),
                    "--format",
                    "json",
                    "sessions",
                ],
                [
                    sys.executable,
                    str(graph_py),
                    "--data-dir",
                    str(result.data_dir),
                    "--format",
                    "json",
                    "propositions",
                ],
            ):
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                if proc.returncode != 0 or proc.stderr != "":
                    failures.append(f"LearnHarness reader {cmd} failed: {proc.stderr}")

    return ProtocolReport(passed=not failures, failures=tuple(failures))
