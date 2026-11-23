"""Phase directive prompts and bounded <learnharness_state> renderer."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

if __package__ and "." in __package__:
    from ..ingestion.models import bound_text
    from ..store.models import ChatRecord, GraphNode, PlanTree
    from ..store.plan import derive_plan_statuses, derived_node_status
else:
    from ingestion.models import bound_text
    from store.models import ChatRecord, GraphNode, PlanTree
    from store.plan import derive_plan_statuses, derived_node_status

MAX_STATE_CHARS = 6500

VOICE_RULES = (
    "Voice: Dry register. Zero enthusiasm, praise, or performed reaction "
    "(no 'great question', no 'excellent'). Zero agreement bias — name a wrong "
    "answer or misconception plainly ('That's not right', 'that's a misconception'). "
    "No padding, no hedging, no false precision."
)

PROBE_DIRECTIVE = (
    "Phase: PROBE — Measure what the learner already holds and make their goal concrete.\n"
    "- Consult prior Knowledge Graph hits; never re-probe strands already shown solid.\n"
    "- Binary-search their floor and ceiling with one short discriminating question via "
    "`lh_probe_question`.\n"
    "- Do NOT teach during probe. Once you have enough evidence to plan, call `lh_probe_done` "
    "(with no question outstanding) and write a brief closing sentence."
)

PLAN_DIRECTIVE = (
    "Phase: PLAN — Author a minimal Mermaid `graph TD` dependency DAG via `lh_plan_init`.\n"
    "- Stress-test roots: anchor on genuine unconditional truths, not disguised theorems.\n"
    "- Use lowercase slug IDs (a-z, 0-9, `-`, `_`) and `a --> b` requires-edges.\n"
    "- Explain the approach briefly in prose without redrawing the Mermaid diagram.\n"
    "- Presenting the plan ends your turn; wait for learner confirmation before teaching."
)

TEACH_DIRECTIVE = (
    "Phase: TEACH — Move one reasoning step at a time (Principle i: unconditional truths first; "
    "Principle ii: motivated discovery — 'how could I have discovered this?').\n"
    "- One fact, one reasoning move per turn. Use `lh_teach_question` (`predict` before teaching "
    "the next step, `check` after teaching prose is complete).\n"
    "- Pre-commit `committed_answer` and `misconception_signals` in `lh_teach_question` before "
    "seeing the learner's reply.\n"
    "- On a miss, name the misconception plainly and repair step-by-step; call `lh_plan_init` "
    "to restructure if a missing foundation surfaces.\n"
    "- Call `lh_complete_session` once the goal sits inside a generative structure."
)

_PHASE_DIRECTIVES: dict[str, str] = {
    "probe": PROBE_DIRECTIVE,
    "plan": PLAN_DIRECTIVE,
    "teach": TEACH_DIRECTIVE,
}


def format_plan_summary(
    tree: PlanTree,
    messages: Sequence[Mapping[str, Any]],
    *,
    max_chars: int = 1600,
) -> str:
    """Render compact plan nodes with derived [current] / [visited] / [upcoming] statuses."""
    statuses = derive_plan_statuses(tree, messages)
    lines: list[str] = [f"Plan v{tree.version} ({len(tree.nodes)} nodes):"]
    for node in tree.nodes:
        st = derived_node_status(statuses, node.id)
        marker = f"[{st}]"
        lines.append(f"- {marker} {node.id}: {node.title}")
    if tree.edges:
        edge_str = ", ".join(f"{e.from_id}->{e.to_id}" for e in tree.edges)
        lines.append(f"Edges: {edge_str}")
    text = "\n".join(lines)
    if len(text) <= max_chars:
        return text
    bounded, _ = bound_text(text, max_chars)
    return bounded


def _format_pending_question(pending: Mapping[str, Any], *, max_chars: int = 1200) -> str:
    kind = str(pending.get("kind") or "question")
    q_type = str(pending.get("question_type") or kind)
    node_id = str(pending.get("node_id") or "")
    question = str(pending.get("question") or "").strip()
    committed = str(pending.get("committed_answer") or "").strip()
    signals = pending.get("misconception_signals") or []
    parts = [f"Pending {q_type}" + (f" (node `{node_id}`)" if node_id else "") + f": {question}"]
    if committed:
        parts.append(f"Pre-committed answer: {committed}")
    if isinstance(signals, Sequence) and not isinstance(signals, str) and signals:
        parts.append("Misconception signals: " + "; ".join(str(s) for s in signals))
    if committed:
        parts.append(
            "Evaluate the learner's reply honestly against your pre-committed answer with zero agreement bias."
        )
    text = "\n".join(parts)
    if len(text) <= max_chars:
        return text
    bounded, _ = bound_text(text, max_chars)
    return bounded


def _format_graph_hits(graph_hits: Sequence[GraphNode], *, max_chars: int = 900) -> str:
    if not graph_hits:
        return ""
    lines = ["Prior Knowledge Graph hits (already covered foundations):"]
    for node in graph_hits:
        stmt = " ".join(node.statement.split())
        lines.append(f"- {node.id} | {node.name}: {stmt}")
    text = "\n".join(lines)
    if len(text) <= max_chars:
        return text
    bounded, _ = bound_text(text, max_chars)
    return bounded


def render_turn_state(
    record: ChatRecord,
    *,
    graph_hits: Sequence[GraphNode] = (),
    source_excerpt: str = "",
    pending_question: Mapping[str, Any] | None = None,
    missed_question_nudge: bool = False,
    max_chars: int = MAX_STATE_CHARS,
) -> str:
    """Render <learnharness_state> strictly bounded to <= max_chars."""
    open_tag = "<learnharness_state>\n"
    close_tag = "\n</learnharness_state>"
    inner_budget = max(0, max_chars - len(open_tag) - len(close_tag))

    hermes = record.hermes
    phase = hermes.phase if hermes is not None else "probe"
    status = hermes.status if hermes is not None else "active"
    directive = _PHASE_DIRECTIVES.get(phase, PROBE_DIRECTIVE)

    # Tier 1: Core identity, phase directive, and voice (always kept first).
    header = (
        f"Session: {record.id} | Title: {record.title} | Phase: {phase} | Status: {status}\n"
        f"{directive}\n"
        f"{VOICE_RULES}"
    )

    sections: list[str] = [header]
    used = len(header)

    def _try_append(block: str, *, trim_to_fit: bool = False) -> None:
        nonlocal used
        clean = block.strip()
        if not clean:
            return
        sep = 2  # "\n\n"
        remaining = inner_budget - used - sep
        if remaining <= 40:
            return
        if len(clean) <= remaining:
            sections.append(clean)
            used += sep + len(clean)
        elif trim_to_fit:
            bounded, _ = bound_text(clean, remaining)
            if bounded.strip():
                sections.append(bounded.strip())
                used += sep + len(bounded.strip())

    # Tier 2: Pre-committed grading block & missed-question nudge.
    if pending_question:
        _try_append(_format_pending_question(pending_question, max_chars=1200), trim_to_fit=True)

    if missed_question_nudge and phase == "teach":
        _try_append(
            "CORRECTION: Your previous teach turn ended without calling `lh_teach_question`. "
            "Unless answering a quick logistical side-question, finish this reasoning step with "
            "`lh_teach_question` (`predict` or `check`).",
            trim_to_fit=True,
        )

    # Tier 3: Plan summary (in plan / teach) and probe summary.
    if record.tree is not None and phase in ("plan", "teach"):
        _try_append(
            format_plan_summary(record.tree, record.messages, max_chars=1500),
            trim_to_fit=True,
        )

    if hermes is not None and hermes.probe_summary and phase in ("plan", "teach"):
        _try_append(f"Probe Summary:\n{hermes.probe_summary.strip()}", trim_to_fit=True)

    # Tier 4: Knowledge Graph hits.
    if graph_hits:
        _try_append(_format_graph_hits(graph_hits, max_chars=800), trim_to_fit=True)

    # Tier 5: Source excerpt (uses remaining budget, smaller cap in teach).
    clean_excerpt = (source_excerpt or "").strip()
    if clean_excerpt:
        source_cap = 1800 if phase in ("probe", "plan") else 600
        remaining = inner_budget - used - 2
        if remaining > 80:
            cap = min(source_cap, remaining - 20)
            if cap > 40:
                bounded_src, _ = bound_text(clean_excerpt, cap)
                _try_append(f"Source Reference:\n{bounded_src}", trim_to_fit=True)

    body = "\n\n".join(sections)
    if len(body) > inner_budget:
        body = body[:inner_budget].rstrip()

    rendered = f"{open_tag}{body}{close_tag}"
    if len(rendered) > max_chars:
        rendered = rendered[:max_chars]
    return rendered
