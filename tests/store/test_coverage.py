"""Tests for store.coverage teacher-prose fingerprinting and batching."""

from __future__ import annotations

import hashlib
import json

from store.coverage import (
    batch_runs,
    batch_tag,
    coverage_of,
    message_fingerprint,
    message_view_lines,
    teacher_prose_blocks,
)
from store.models import CoverageEntry


def test_message_fingerprint_matches_js_json_stringify_sha256_vector() -> None:
    msg = {
        "id": "msg_1",
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "Internal reasoning"},
            {"type": "text", "text": "  Attention ⟹ scales O(n²).  "},
            {"type": "toolCall", "id": "c1", "name": "lh_check", "arguments": {"nodeId": "a"}},
            {
                "type": "toolCall",
                "id": "c2",
                "name": "send_to_user",
                "arguments": {"message": 'Think about "keys" & queries.'},
            },
        ],
    }
    lines = message_view_lines(msg, "msg_1")
    assert lines == [
        "TEACHER [msg_1] Attention ⟹ scales O(n²).",
        'TEACHER [msg_1] Think about "keys" & queries.',
    ]
    expected_json = json.dumps(["assistant", lines], separators=(",", ":"), ensure_ascii=False)
    expected_hash = hashlib.sha256(expected_json.encode("utf-8")).hexdigest()
    assert message_fingerprint(msg) == expected_hash


def test_non_teacher_and_failed_output_messages_are_invisible() -> None:
    messages = [
        {"id": "u1", "role": "user", "content": "Hello"},
        {"id": "t1", "role": "toolResult", "toolName": "lh_check", "content": "Answer"},
        {"id": "m1", "role": "custom", "customType": "probe-handoff", "content": "Handoff"},
        {
            "id": "a_err",
            "role": "assistant",
            "stopReason": "aborted",
            "content": [
                {
                    "type": "toolCall",
                    "id": "c_abort",
                    "name": "send_to_user",
                    "arguments": {"message": "Aborted"},
                },
            ],
        },
        {
            "id": "a_tool_err",
            "role": "assistant",
            "content": [
                {
                    "type": "toolCall",
                    "id": "c_fail",
                    "name": "send_to_user",
                    "arguments": {"message": "Failed"},
                },
            ],
        },
        {
            "id": "tr_fail",
            "role": "toolResult",
            "toolName": "send_to_user",
            "toolCallId": "c_fail",
            "isError": True,
            "content": "error",
        },
        {
            "id": "a_ok",
            "role": "assistant",
            "content": [{"type": "text", "text": "Visible teaching prose."}],
        },
    ]

    assert teacher_prose_blocks(messages) == ["Visible teaching prose."]
    summary = coverage_of(messages, [], "chat_1234567890ab")
    assert summary.uncovered_count == 1
    assert summary.covered_count == 0
    assert summary.slots[summary.uncovered[0]].message_id == "a_ok"


def test_coverage_diff_batch_runs_and_batch_tag() -> None:
    m1 = {
        "id": "m1",
        "role": "assistant",
        "content": [{"type": "text", "text": "A" * 40}],
    }  # ~14 tokens
    m2 = {
        "id": "m2",
        "role": "assistant",
        "content": [{"type": "text", "text": "B" * 40}],
    }  # ~14 tokens
    m3 = {
        "id": "m3",
        "role": "assistant",
        "content": [{"type": "text", "text": "C" * 200}],
    }  # > budget
    messages = [m1, m2, m3]

    fp1 = message_fingerprint(m1)
    entries = [
        CoverageEntry(
            chat_id="chat_1",
            message_id="m1",
            fp=fp1,
            tokens=14,
            extracted_at="2026-11-22T00:00:00Z",
        )
    ]
    summary = coverage_of(messages, entries, "chat_1")
    assert summary.covered_count == 1
    assert summary.uncovered_count == 2
    assert summary.uncovered == (1, 2)

    batches = batch_runs(summary.slots, summary.uncovered, budget=30)
    assert len(batches) == 2
    assert [slot.message_id for slot in batches[0]] == ["m2"]
    assert [slot.message_id for slot in batches[1]] == ["m3"]

    tag_before = batch_tag(batches[0])
    assert len(tag_before) == 12
    assert tag_before == batch_tag(batches[0])

    # Mutating m2 changes its fingerprint and therefore batch_tag
    m2_edited = {
        "id": "m2",
        "role": "assistant",
        "content": [{"type": "text", "text": "B" * 39 + "!"}],
    }
    summary_edited = coverage_of([m1, m2_edited, m3], entries, "chat_1")
    batches_edited = batch_runs(summary_edited.slots, summary_edited.uncovered, budget=30)
    assert batch_tag(batches_edited[0]) != tag_before
