"""Hermes ctx.llm adapter, context-preserving thread spawner, and idle/aux task registration."""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable
from typing import Any

from .errors import LlmStructuredError
from .models import StructuredCallResult
from .pipeline import GraphSteward

logger = logging.getLogger(__name__)


class HermesLlmAdapter:
    """Bridges Hermes PluginContext.llm.complete_structured to StructuredLlmClient."""

    def __init__(self, llm_facade: Any) -> None:
        self._llm = llm_facade

    def complete_structured(
        self,
        *,
        instructions: str,
        user_text: str,
        json_schema: dict[str, Any],
        schema_name: str,
        purpose: str,
        task: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> StructuredCallResult:
        try:
            res = self._llm.complete_structured(
                instructions=instructions,
                input=[{"type": "text", "text": user_text}],
                json_schema=json_schema,
                json_mode=True,
                schema_name=schema_name,
                temperature=temperature,
                max_tokens=max_tokens,
                purpose=purpose,
                task=task,
            )
        except Exception as exc:
            raise LlmStructuredError(f"Hermes ctx.llm structured call failed: {exc}") from exc

        raw_text = str(getattr(res, "text", "") or "")
        parsed = getattr(res, "parsed", None)
        if not isinstance(parsed, dict) and raw_text.strip():
            try:
                loaded = json.loads(raw_text)
                if isinstance(loaded, dict):
                    parsed = loaded
            except ValueError:
                parsed = None

        usage = getattr(res, "usage", None)
        input_tokens = int(getattr(usage, "input_tokens", 0) or 0) if usage is not None else 0
        output_tokens = int(getattr(usage, "output_tokens", 0) or 0) if usage is not None else 0
        model = str(getattr(res, "model", "") or "")

        return StructuredCallResult(
            parsed=parsed if isinstance(parsed, dict) else None,
            raw_text=raw_text,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )


def spawn_hermes_thread(target: Callable[[], None], name: str) -> threading.Thread:
    """Spawn a background thread preserving Hermes profile/secret contextvars when available."""
    try:
        from agent.memory_provider import spawn_context_thread  # type: ignore[import-not-found]

        return spawn_context_thread(target=target, name=name)
    except ImportError:
        thread = threading.Thread(target=target, name=name, daemon=True)
        thread.start()
        return thread


def register_with_hermes(ctx: Any, steward: GraphSteward) -> None:
    """Register the auxiliary LLM task slot and idle catch-up sweep with Hermes."""
    ctx.register_auxiliary_task(
        steward.config.aux_task_key,
        display_name="LearnHarness Graph Steward",
        description=(
            "Extract core propositions and reasoning chains from completed teaching "
            "sessions into the Knowledge Graph."
        ),
    )

    def _idle_sweep(_run: Any) -> str | None:
        if not steward.config.enabled:
            return None
        try:
            outcomes = steward.sweep_uncovered_sessions()
        except Exception as exc:
            logger.warning("LearnHarness idle sweep failed (non-fatal): %s", exc)
            return f"error: {exc}"
        if not outcomes:
            return None
        extracted = sum(1 for o in outcomes if o.status == "extracted")
        nodes = sum(o.nodes_added for o in outcomes)
        chains = sum(o.chains_added for o in outcomes)
        return f"extracted={extracted}/{len(outcomes)} nodes=+{nodes} chains=+{chains}"

    ctx.register_idle_task(
        "graph-steward",
        _idle_sweep,
        interval_hours=steward.config.idle_interval_hours,
        min_idle_hours=steward.config.idle_min_idle_hours,
    )
