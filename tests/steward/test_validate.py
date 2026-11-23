"""Tests for steward.validate payload parsers and deterministic invariants."""

from __future__ import annotations

from steward.validate import (
    parse_audit_payload,
    parse_findings_payload,
    validate_audit_links,
    validate_findings_chains,
    validate_session_anchors,
)
from store.models import (
    AuditLink,
    AuditVerdicts,
    ExtractedChain,
    ExtractedProposition,
    SessionFindings,
)


def test_parse_findings_payload_refuses_omitted_chains_and_bad_propositions() -> None:
    parsed, err = parse_findings_payload({"propositions": []})
    assert parsed is None
    assert "chains" in (err or "")

    parsed, err = parse_findings_payload(
        {
            "propositions": [{"id": "p1", "name": "A", "statement": "Stmt"}],
            "chains": [],
        }
    )
    assert parsed is None
    assert "messageId" in (err or "")

    ok, err = parse_findings_payload(
        {
            "propositions": [
                {
                    "id": "p1",
                    "name": "A",
                    "statement": "Stmt",
                    "messageId": "m1",
                    "aliases": ["alias1"],
                }
            ],
            "chains": [],
        }
    )
    assert err is None
    assert ok is not None
    assert ok.propositions[0].aliases == ("alias1",)


def test_validate_session_anchors_and_chains_and_audit_links() -> None:
    findings = SessionFindings(
        propositions=(
            ExtractedProposition("p1", "A", "Stmt A", message_id="m_other"),
            ExtractedProposition("p2", "B", "Stmt B", message_id="m1"),
        ),
        chains=(ExtractedChain(("p1", "n_existing"), "p2"),),
    )
    anchor_err = validate_session_anchors(findings, frozenset({"m1"}))
    assert anchor_err is not None
    assert "m_other" in anchor_err

    valid_findings = SessionFindings(
        propositions=(
            ExtractedProposition("p1", "A", "Stmt A", message_id="m1"),
            ExtractedProposition("p2", "B", "Stmt B", message_id="m1"),
        ),
        chains=(ExtractedChain(("p1", "n_existing"), "p2"),),
    )
    assert validate_session_anchors(valid_findings, frozenset({"m1"})) is None
    assert validate_findings_chains(valid_findings, frozenset({"n_existing"})) is None

    bad_endpoint = SessionFindings(
        propositions=valid_findings.propositions,
        chains=(ExtractedChain(("p1", "n_missing"), "p2"),),
    )
    assert "n_missing" in (validate_findings_chains(bad_endpoint, frozenset({"n_existing"})) or "")

    self_premise = SessionFindings(
        propositions=valid_findings.propositions,
        chains=(ExtractedChain(("p1", "p2"), "p2"),),
    )
    assert "own premise" in (validate_findings_chains(self_premise, frozenset()) or "")

    verdicts, err = parse_audit_payload({"links": [{"id": "p1", "linkTo": "n_existing"}]})
    assert err is None and verdicts is not None
    assert (
        validate_audit_links(verdicts, frozenset({"p1", "p2"}), frozenset({"n_existing"})) is None
    )

    bad_target = AuditVerdicts(links=(AuditLink("p1", "n_unknown"),))
    assert "n_unknown" in (
        validate_audit_links(bad_target, frozenset({"p1"}), frozenset({"n_existing"})) or ""
    )

    bad_finding = AuditVerdicts(links=(AuditLink("p_missing", "n_existing"),))
    assert "p_missing" in (
        validate_audit_links(bad_finding, frozenset({"p1"}), frozenset({"n_existing"})) or ""
    )

    assert parse_findings_payload("not a dict")[0] is None
    assert parse_findings_payload({"chains": []})[0] is None
    assert parse_findings_payload({"propositions": [123], "chains": []})[0] is None
    assert (
        parse_findings_payload(
            {
                "propositions": [{"id": "", "name": "N", "statement": "S", "messageId": "m1"}],
                "chains": [],
            }
        )[0]
        is None
    )
    assert (
        parse_findings_payload(
            {
                "propositions": [{"id": "p1", "name": "", "statement": "S", "messageId": "m1"}],
                "chains": [],
            }
        )[0]
        is None
    )
    assert (
        parse_findings_payload(
            {
                "propositions": [{"id": "p1", "name": "N", "statement": "", "messageId": "m1"}],
                "chains": [],
            }
        )[0]
        is None
    )
    assert (
        parse_findings_payload(
            {"propositions": [], "chains": [{"premises": "bad", "conclusion": "p1"}]}
        )[0]
        is None
    )
    assert (
        parse_findings_payload(
            {"propositions": [], "chains": [{"premises": ["p1"], "conclusion": ""}]}
        )[0]
        is None
    )
    assert parse_audit_payload("not a dict")[0] is None
    assert parse_audit_payload({})[0] is None
    assert parse_audit_payload({"links": [{"id": "", "linkTo": "n_1"}]})[0] is None
    assert parse_audit_payload({"links": [{"id": "p1", "linkTo": ""}]})[0] is None
