"""Public API for the LearnHarness phase engine."""

from __future__ import annotations

from .commands import handle_learn_command
from .hooks import LearnHarnessHooks
from .prompts import MAX_STATE_CHARS, format_plan_summary, render_turn_state
from .runtime import HarnessConfig, LearnHarnessPlugin
from .schemas import TOOL_SCHEMAS
from .state_machine import (
    LH_TOOLS,
    GateDecision,
    Phase,
    TurnGate,
    evaluate_tool_gate,
    next_phase_after_tool,
    validate_teach_node_id,
)
from .tools import build_tool_handlers

__all__ = [
    "GateDecision",
    "HarnessConfig",
    "LH_TOOLS",
    "LearnHarnessHooks",
    "LearnHarnessPlugin",
    "MAX_STATE_CHARS",
    "Phase",
    "TOOL_SCHEMAS",
    "TurnGate",
    "build_tool_handlers",
    "evaluate_tool_gate",
    "format_plan_summary",
    "handle_learn_command",
    "next_phase_after_tool",
    "render_turn_state",
    "validate_teach_node_id",
]
