"""Mermaid plan_init DAG parser, validator, and transcript-derived status calculator."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from .errors import PlanTreeError
from .models import DerivedPlanStatuses, PlanEdge, PlanNode, PlanTree

HEADER_RE = re.compile(r"^(graph|flowchart)\s+(td|tb|lr|rl|bt)\s*$", re.IGNORECASE)
SLUG_RE = re.compile(r"^[a-z0-9]+([_-][a-z0-9]+)*$")
ARROW_RE = re.compile(r"-->|==>|-\.\->")
ENDPOINT_RE = re.compile(r'^([^\s()\[\]]+)\s*(?:\[([^\[\]]*)\]|\(\s*"([^"]*)"\s*\)|\(([^()]*)\))?$')
TEACHING_QUESTION_TOOLS = frozenset(
    {"quiz", "explain", "lh_check", "lh_predict", "lh_teach_question"}
)


@dataclass(frozen=True, slots=True)
class ParsedPlan:
    nodes: tuple[PlanNode, ...]
    edges: tuple[PlanEdge, ...]


@dataclass(frozen=True, slots=True)
class PlanParseResult:
    ok: bool
    problems: tuple[str, ...]
    plan: ParsedPlan | None = None


@dataclass(frozen=True, slots=True)
class _Endpoint:
    id: str
    label: str


def _parse_endpoint(text: str) -> _Endpoint | None:
    match = ENDPOINT_RE.fullmatch(text.strip())
    if not match or not match.group(1):
        return None
    label = (match.group(2) or match.group(3) or match.group(4) or "").strip()
    if len(label) >= 2 and (
        (label.startswith('"') and label.endswith('"'))
        or (label.startswith("'") and label.endswith("'"))
    ):
        label = label[1:-1].strip()
    return _Endpoint(id=match.group(1), label=label)


def parse_mermaid_plan(mermaid: str) -> PlanParseResult:
    """Parse the Mermaid plan subset, collecting all 1-based line-numbered problems."""
    problems: list[str] = []
    lines = mermaid.splitlines()

    first = next(
        (
            idx
            for idx, line in enumerate(lines)
            if line.strip() and not line.strip().startswith("%%")
        ),
        -1,
    )
    if first == -1:
        return PlanParseResult(
            ok=False,
            problems=(
                "The plan is empty — expected a `graph TD` block with nodes and `-->` requires-edges.",
            ),
        )

    header = lines[first].strip()
    if not HEADER_RE.fullmatch(header):
        problems.append(
            f"line {first + 1}: expected the header `graph TD` (or flowchart TD/TB) first, got `{header}`."
        )

    nodes: dict[str, str] = {}
    edges: list[PlanEdge] = []
    seen_edges: set[tuple[str, str]] = set()

    def register(ep: _Endpoint, line_no: int) -> None:
        if not SLUG_RE.fullmatch(ep.id):
            problems.append(
                f"line {line_no}: node id `{ep.id}` must be a lowercase slug (a-z, 0-9, joined by hyphens or underscores — e.g. `chain-rule-intuition`); ids are permanent and checks reference them."
            )
            return
        if ep.id not in nodes:
            nodes[ep.id] = ep.label if ep.label else ep.id
        elif ep.label and nodes[ep.id] == ep.id:
            nodes[ep.id] = ep.label

    for idx in range(first + 1, len(lines)):
        line = lines[idx].strip()
        line_no = idx + 1
        if not line or line.startswith("%%"):
            continue

        segments = ARROW_RE.split(line)
        if len(segments) >= 2:
            endpoints: list[_Endpoint] = []
            unreadable = False
            for seg in segments:
                ep = _parse_endpoint(seg)
                if ep is None:
                    problems.append(
                        f"line {line_no}: can't read the edge `{line}` — expected `a[title] --> b[title]` (chains like `a --> b --> c` are fine)."
                    )
                    unreadable = True
                    break
                endpoints.append(ep)
            if not unreadable:
                for ep in endpoints:
                    register(ep, line_no)
                for k in range(len(endpoints) - 1):
                    src = endpoints[k]
                    dst = endpoints[k + 1]
                    if src.id == dst.id:
                        problems.append(
                            f"line {line_no}: self-loop `{src.id} --> {dst.id}` — a node can't require itself."
                        )
                        continue
                    edge_key = (src.id, dst.id)
                    if edge_key not in seen_edges:
                        seen_edges.add(edge_key)
                        edges.append(PlanEdge(from_id=src.id, to_id=dst.id))
        else:
            node = _parse_endpoint(line)
            if node is None:
                problems.append(
                    f"line {line_no}: can't parse `{line}` — ids are the strict part (lowercase slugs: a-z, 0-9, hyphens, underscores); node lines (`slug[title]`) and requires-edges (`a --> b`) are the accepted forms; subgraphs, styles, and classes are not part of the subset."
                )
                continue
            register(node, line_no)

    if problems:
        return PlanParseResult(ok=False, problems=tuple(problems))
    if not nodes:
        return PlanParseResult(
            ok=False,
            problems=("No nodes found — the plan needs at least one.",),
        )

    plan = ParsedPlan(
        nodes=tuple(PlanNode(id=node_id, title=title) for node_id, title in nodes.items()),
        edges=tuple(edges),
    )
    return PlanParseResult(ok=True, problems=(), plan=plan)


def _creates_cycle(edges: Sequence[PlanEdge], from_id: str, to_id: str) -> bool:
    adjacency: dict[str, list[str]] = {}
    for edge in edges:
        adjacency.setdefault(edge.from_id, []).append(edge.to_id)
    stack = [to_id]
    seen: set[str] = set()
    while stack:
        current = stack.pop()
        if current == from_id:
            return True
        if current in seen:
            continue
        seen.add(current)
        stack.extend(adjacency.get(current, ()))
    return False


def create_tree(
    nodes: Sequence[PlanNode],
    edges: Sequence[PlanEdge],
    *,
    previous_version: int = 0,
) -> PlanTree:
    """Validate DAG invariants and return a new immutable PlanTree."""
    if not nodes:
        raise PlanTreeError("Plan tree needs at least one node.")

    node_ids: set[str] = set()
    for node in nodes:
        if not isinstance(node.id, str) or not node.id.strip():
            raise PlanTreeError(
                "Every node needs a non-empty `id` (a stable slug like 'chain-rule-intuition')."
            )
        if not isinstance(node.title, str) or not node.title.strip():
            raise PlanTreeError(f'Node "{node.id}" needs a non-empty `title`.')
        if node.id in node_ids:
            raise PlanTreeError(f'Duplicate node id "{node.id}" — node ids must be unique.')
        node_ids.add(node.id)

    accepted: list[PlanEdge] = []
    seen_edges: set[tuple[str, str]] = set()
    for edge in edges:
        if edge.from_id not in node_ids:
            raise PlanTreeError(
                f'Edge `from` references unknown node id "{edge.from_id}" — it is not in the tree.'
            )
        if edge.to_id not in node_ids:
            raise PlanTreeError(
                f'Edge `to` references unknown node id "{edge.to_id}" — it is not in the tree.'
            )
        if edge.from_id == edge.to_id:
            raise PlanTreeError(
                f'Edge "{edge.from_id}" -> "{edge.to_id}" is a self-loop — a node cannot require itself.'
            )
        key = (edge.from_id, edge.to_id)
        if key in seen_edges:
            raise PlanTreeError(
                f'Edge "{edge.from_id}" -> "{edge.to_id}" already exists — duplicate edges are not allowed.'
            )
        if _creates_cycle(accepted, edge.from_id, edge.to_id):
            raise PlanTreeError(
                f'Edge "{edge.from_id}" -> "{edge.to_id}" would create a cycle: "{edge.to_id}" already leads back to "{edge.from_id}".'
            )
        seen_edges.add(key)
        accepted.append(PlanEdge(from_id=edge.from_id, to_id=edge.to_id))

    return PlanTree(
        nodes=tuple(PlanNode(id=n.id, title=n.title, summary=n.summary) for n in nodes),
        edges=tuple(accepted),
        version=previous_version + 1,
    )


def parse_and_create_tree(mermaid: str, *, previous_version: int = 0) -> PlanTree:
    """Parse Mermaid text and validate it into an immutable PlanTree."""
    parsed = parse_mermaid_plan(mermaid)
    if not parsed.ok or parsed.plan is None:
        raise PlanTreeError("\n".join(parsed.problems))
    return create_tree(parsed.plan.nodes, parsed.plan.edges, previous_version=previous_version)


def derive_plan_statuses(
    tree: PlanTree,
    messages: Sequence[Mapping[str, Any]],
) -> DerivedPlanStatuses:
    """Derive current and visited node IDs strictly from tagged teaching question calls."""
    valid_ids = {node.id for node in tree.nodes}
    runs: list[str] = []
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, Mapping):
                continue
            if block.get("type") != "toolCall":
                continue
            if block.get("name") not in TEACHING_QUESTION_TOOLS:
                continue
            args = block.get("arguments")
            if not isinstance(args, Mapping):
                continue
            node_id = args.get("nodeId")
            if not isinstance(node_id, str):
                node_id = args.get("node_id")
            if not isinstance(node_id, str) or node_id not in valid_ids:
                continue
            if not runs or runs[-1] != node_id:
                runs.append(node_id)

    current = runs[-1] if runs else None
    visited = frozenset(runs[:-1])
    return DerivedPlanStatuses(current=current, visited=visited)


def derived_node_status(
    statuses: DerivedPlanStatuses,
    node_id: str,
) -> Literal["current", "visited", "upcoming"]:
    """Return display status for one node ID given derived statuses."""
    if statuses.current == node_id:
        return "current"
    if node_id in statuses.visited:
        return "visited"
    return "upcoming"
