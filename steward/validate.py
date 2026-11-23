"""Deterministic payload parsers and validators for Extractor and Auditor outputs."""

from __future__ import annotations

from collections.abc import Set as AbstractSet
from typing import Any

if __package__ and "." in __package__:
    from ..store.models import (
        AuditLink,
        AuditVerdicts,
        ExtractedChain,
        ExtractedProposition,
        SessionFindings,
    )
else:
    from store.models import (
        AuditLink,
        AuditVerdicts,
        ExtractedChain,
        ExtractedProposition,
        SessionFindings,
    )


def parse_findings_payload(raw: Any) -> tuple[SessionFindings | None, str | None]:
    """Parse raw Extractor JSON into SessionFindings, refusing omitted top-level chains."""
    if not isinstance(raw, dict):
        return None, "Extractor output must be a JSON object with `propositions` and `chains`."
    if "propositions" not in raw or not isinstance(raw["propositions"], list):
        return None, "Extractor output is missing required `propositions` array."
    if "chains" not in raw or not isinstance(raw["chains"], list):
        return (
            None,
            'Extractor output is missing required `chains` array — pass "chains": [] when no arguments exist.',
        )

    propositions: list[ExtractedProposition] = []
    for idx, item in enumerate(raw["propositions"]):
        if not isinstance(item, dict):
            return None, f"propositions[{idx}] must be an object."
        pid = item.get("id")
        name = item.get("name")
        statement = item.get("statement")
        message_id = item.get("messageId")
        aliases_raw = item.get("aliases", [])
        if not isinstance(pid, str) or not pid.strip():
            return None, f"propositions[{idx}] is missing non-empty string `id`."
        if not isinstance(name, str) or not name.strip():
            return None, f'propositions: "{pid}" is missing non-empty string `name`.'
        if not isinstance(statement, str) or not statement.strip():
            return None, f'propositions: "{pid}" is missing non-empty string `statement`.'
        if not isinstance(message_id, str):
            return (
                None,
                f'propositions: "{pid}" is missing `messageId` — copy the id from the passage\'s "TEACHER [id]" label.',
            )
        if not isinstance(aliases_raw, list) or not all(isinstance(a, str) for a in aliases_raw):
            return None, f'propositions: "{pid}" has invalid `aliases` (expected list of strings).'
        propositions.append(
            ExtractedProposition(
                id=pid.strip(),
                name=name.strip(),
                statement=statement.strip(),
                aliases=tuple(a.strip() for a in aliases_raw if a.strip()),
                message_id=message_id.strip(),
            )
        )

    chains: list[ExtractedChain] = []
    for idx, item in enumerate(raw["chains"]):
        if not isinstance(item, dict):
            return None, f"chains[{idx}] must be an object."
        premises = item.get("premises")
        conclusion = item.get("conclusion")
        if not isinstance(premises, list) or not all(isinstance(p, str) for p in premises):
            return None, f"chains[{idx}].premises must be an array of string ids."
        if not isinstance(conclusion, str) or not conclusion.strip():
            return None, f"chains[{idx}].conclusion must be a non-empty string id."
        chains.append(
            ExtractedChain(
                premises=tuple(p.strip() for p in premises if p.strip()),
                conclusion=conclusion.strip(),
            )
        )

    return SessionFindings(propositions=tuple(propositions), chains=tuple(chains)), None


def validate_session_anchors(
    findings: SessionFindings,
    batch_message_ids: AbstractSet[str],
) -> str | None:
    """Ensure every extracted proposition anchors to a teacher passage in this batch."""
    for prop in findings.propositions:
        mid = (prop.message_id or "").strip()
        if not mid:
            return (
                f'propositions: "{prop.id}" is missing messageId — copy the id from '
                'the passage\'s "TEACHER [id]" label.'
            )
        if mid not in batch_message_ids:
            return (
                f'propositions: "{prop.id}" names messageId "{mid}", which is not in '
                "this stretch's TEACHER [id] passages."
            )
    return None


def validate_findings_chains(
    findings: SessionFindings,
    existing_node_ids: AbstractSet[str],
) -> str | None:
    """Validate chain premises, conclusion resolution, and non-self-entailment."""
    local_ids = {prop.id for prop in findings.propositions}
    for chain in findings.chains:
        if not chain.premises:
            return (
                "chains: premises must name at least one proposition — a proposition with no "
                "argument stays in the propositions list alone."
            )
        for endpoint in (*chain.premises, chain.conclusion):
            if endpoint not in local_ids and endpoint not in existing_node_ids:
                return (
                    f'chains: "{endpoint}" is neither a submitted proposition id nor an existing '
                    "idea id from THE GRAPH SO FAR — every premise and conclusion must resolve."
                )
        if chain.conclusion in chain.premises:
            return "chains: a conclusion cannot be its own premise."
    return None


def parse_audit_payload(raw: Any) -> tuple[AuditVerdicts | None, str | None]:
    """Parse raw Auditor JSON into AuditVerdicts."""
    if not isinstance(raw, dict):
        return None, "Auditor output must be a JSON object with a `links` array."
    if "links" not in raw or not isinstance(raw["links"], list):
        return (
            None,
            'Auditor output is missing required `links` array — pass "links": [] when none match.',
        )

    links: list[AuditLink] = []
    for idx, item in enumerate(raw["links"]):
        if not isinstance(item, dict):
            return None, f"links[{idx}] must be an object."
        fid = item.get("id")
        link_to = item.get("linkTo")
        if not isinstance(fid, str) or not fid.strip():
            return None, f"links[{idx}].id must be a non-empty finding id."
        if not isinstance(link_to, str) or not link_to.strip():
            return None, f'links[{idx}].linkTo for "{fid}" must be an existing node id.'
        links.append(AuditLink(id=fid.strip(), link_to=link_to.strip()))

    return AuditVerdicts(links=tuple(links)), None


def validate_audit_links(
    verdicts: AuditVerdicts,
    finding_ids: AbstractSet[str],
    existing_node_ids: AbstractSet[str],
) -> str | None:
    """Ensure every audit link references a valid finding id and existing graph node id."""
    seen: dict[str, str] = {}
    for link in verdicts.links:
        if link.id not in finding_ids:
            return f'links: "{link.id}" is not a proposition id in the submitted findings.'
        if not link.link_to or link.link_to not in existing_node_ids:
            return (
                f'links: "{link.id}" targets unknown node id "{link.link_to}" — only link to '
                "existing candidate node ids."
            )
        prev = seen.get(link.id)
        if prev is not None and prev != link.link_to:
            return f'links: "{link.id}" has conflicting linkTo targets ({prev} vs {link.link_to}).'
        seen[link.id] = link.link_to
    return None
