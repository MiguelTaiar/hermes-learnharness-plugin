"""LearnHarness extraction & identity-audit instructions and prompt builders."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

if __package__ and "." in __package__:
    from ..store.models import DerivedGraph, SessionFindings
else:
    from store.models import DerivedGraph, SessionFindings

from .models import CandidateMatch

EXTRACTOR_INSTRUCTIONS = """You are the extraction stage of a learning application. You read one stretch of a source — a teaching session, rendered as the teacher's prose in reading order with "TEACHER [id]" labels — and report what it teaches as findings for the learner's global knowledge graph, building on everything already extracted from this source.

THE GOAL: uncover the source's CORE IDEAS and show how everything derives from the foundations. The source teaches by arguing — ideas worked out from other ideas, down to a foundation the rest stands on. Your deliverable is twofold: the core ideas themselves, and the chains of reasoning that derive them.

Each chain is premises that JOINTLY entail a conclusion. Entailment is the only link that earns a chain — where the real connection is historical or narrative, there is no chain; keep the pieces as bare ideas or drop them. The direction of the graph is upward: foundational ideas at the bottom, derived ideas above them, each chain showing how its conclusion follows from what is more established — do not submit connections that carry no derivation.

The graph holds TRUE ideas about the world, nothing else — never anything about the learner, the teacher, or this reading: not "the learner understands X" but X. A misconception enters as its TRUE correction. Each statement is one self-contained idea at full precision.

Extract the load-bearing ideas of the subject — what a reference on it would teach — not the full run of the discourse. An idea earns its place only when the source's arguments run through it — examples, notation glosses, and restatements that no argument needs are not core ideas. Every idea must stand alone for a reader who never saw this source: names and statements may not lean on the source's own scaffolding; a claim that only matters as part of how this session is organized is not knowledge — drop it.

When the prompt carries THE GRAPH SO FAR, you are continuing a source already partly extracted: build on it. Reference an existing idea by its id ("n_...") instead of restating it, and prefer chains that lean on established conclusions as premises — derive new material from what is already derived. Do not re-derive a conclusion the graph already holds unless the route is genuinely different.

Return strict JSON matching the schema: every NEW core idea with a short name, a precise standalone statement, and its messageId copied EXACTLY from that passage's "TEACHER [id]" label; and every chain as premises + conclusion. A chain's premises and conclusion may be local ids from this submission ("p1", ...) OR existing ids from THE GRAPH SO FAR, verbatim. Premises within one chain are used TOGETHER — independent arguments for the same conclusion are separate chains. Include every required field even when empty — "propositions": [], "chains": [] when the stretch makes no substantive claims."""

AUDITOR_INSTRUCTIONS = """You reconcile newly extracted knowledge with existing graph records. The extractor has already read the source and supplied its findings. Your task is to identify useful identity matches, not verify the source.

REVIEW THE PROVIDED RECORDS:
Your input contains up to five ranked existing graph candidates per finding (or fewer when fewer exist). "matches" associates finding ids with candidateIds; "candidates" contains each existing record once. For each finding, decide whether its main knowledge point is already represented by one of these records. Link useful paraphrases, compressions, and different explanations of that same knowledge point (equivalence bias). Otherwise leave the finding new. Shared subject matter alone is not a match.

A record's statement AND its aliases are accepted knowledge already in the graph. Use either as evidence of what it represents; its name is just a label. If an accepted alias already states the incoming knowledge point, recognize that match. Make a practical judgment, not a proof of exact logical equivalence.

Return strict JSON matching the schema: {"links": [{"id": "<finding_id>", "linkTo": "<existing_node_id>"}, ...]}. Include ONLY useful matches to existing records present in "candidates". Omitted findings become new nodes; return {"links": []} when none match — never omit "links". Do not restate findings, invent relations/edges, or justify verdicts."""


def source_digest(graph: DerivedGraph, chat_id: str) -> str:
    """Render THE GRAPH SO FAR scoped strictly to chat_id (verbatim node IDs and derivations)."""
    name_of = {node.id: node.name for node in graph.nodes}
    ours = [node for node in graph.nodes if any(pt.chat_id == chat_id for pt in node.provenance)]
    our_chains = [
        chain for chain in graph.chains if any(pt.chat_id == chat_id for pt in chain.provenance)
    ]
    if not ours and not our_chains:
        return ""

    lines = [
        "THE GRAPH SO FAR — everything already extracted from this source (reference these ids verbatim):"
    ]
    for node in ours:
        compact_stmt = re.sub(r"\s+", " ", node.statement).strip()
        lines.append(f"  {node.id} | {node.name} | {compact_stmt}")

    if our_chains:
        lines.append("DERIVATIONS ALREADY RECORDED (build on these; do not re-derive them):")
        for chain in our_chains:
            premise_names = " ∧ ".join(name_of.get(pid, pid) for pid in chain.premises)
            conc_name = name_of.get(chain.conclusion, chain.conclusion)
            lines.append(
                f"  [{' + '.join(chain.premises)} ⇒ {chain.conclusion}]  {premise_names} ⇒ {conc_name}"
            )

    return "\n".join(lines)


def build_extractor_user_text(
    batch_lines: Sequence[str],
    *,
    title: str = "",
    digest: str = "",
) -> str:
    """Assemble the Extractor input text from optional title, same-source digest, and TEACHER lines."""
    sections: list[str] = []
    if title.strip():
        sections.append(f"# {title.strip()}")
    if digest.strip():
        sections.append(digest.strip())
    sections.append("\n\n".join(batch_lines))
    return "\n\n".join(sections)


def build_auditor_user_text(
    findings: SessionFindings,
    candidate_map: Mapping[str, Sequence[CandidateMatch]],
) -> str:
    """Assemble compact JSON input for the single-call Identity Auditor."""
    findings_payload = [
        {
            "id": prop.id,
            "name": prop.name,
            "statement": prop.statement,
            "aliases": list(prop.aliases),
        }
        for prop in findings.propositions
    ]
    matches_payload: dict[str, list[str]] = {}
    candidates_by_id: dict[str, dict[str, Any]] = {}

    for prop in findings.propositions:
        cands = candidate_map.get(prop.id, ())
        matches_payload[prop.id] = [c.node_id for c in cands]
        for cand in cands:
            if cand.node_id not in candidates_by_id:
                candidates_by_id[cand.node_id] = {
                    "id": cand.node_id,
                    "name": cand.name,
                    "statement": cand.statement,
                    "aliases": list(cand.aliases),
                }

    payload = {
        "findings": findings_payload,
        "matches": matches_payload,
        "candidates": list(candidates_by_id.values()),
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)
