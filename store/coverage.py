"""Teacher-prose-only extraction coverage fingerprinting and batching."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import Any

from .models import CoverageEntry

SEND_TO_USER_TOOL = "send_to_user"


@dataclass(frozen=True, slots=True)
class CoverageSlot:
    message: Mapping[str, Any]
    message_id: str
    fp: str
    tokens: int


@dataclass(frozen=True, slots=True)
class CoverageSummary:
    slots: tuple[CoverageSlot, ...]
    uncovered: tuple[int, ...]
    covered_tokens: int
    uncovered_tokens: int
    covered_count: int
    uncovered_count: int


def failed_output_call_ids(messages: Sequence[Mapping[str, Any]]) -> frozenset[str]:
    """Identify failed or aborted send_to_user calls so they do not count as delivered teaching."""
    failed: set[str] = set()
    for message in messages:
        role = message.get("role")
        if (
            role == "toolResult"
            and message.get("toolName") == SEND_TO_USER_TOOL
            and message.get("isError")
        ):
            call_id = message.get("toolCallId")
            if isinstance(call_id, str):
                failed.add(call_id)
        elif role == "assistant" and message.get("stopReason") in ("error", "aborted"):
            content = message.get("content")
            if isinstance(content, list):
                for block in content:
                    if (
                        isinstance(block, Mapping)
                        and block.get("type") == "toolCall"
                        and block.get("name") == SEND_TO_USER_TOOL
                        and isinstance(block.get("id"), str)
                    ):
                        failed.add(block["id"])
    return frozenset(failed)


def _send_to_user_text(block: Mapping[str, Any]) -> str | None:
    if block.get("type") != "toolCall" or block.get("name") != SEND_TO_USER_TOOL:
        return None
    args = block.get("arguments")
    if not isinstance(args, Mapping):
        return None
    msg = args.get("message")
    if isinstance(msg, str) and msg.strip():
        return msg
    return None


def user_facing_text_of(
    content: Any,
    failed_output_calls: AbstractSet[str] = frozenset(),
) -> list[str]:
    """Return learner-facing text blocks from assistant content in order."""
    if isinstance(content, str):
        return [content] if content.strip() else []
    if not isinstance(content, list):
        return []
    out: list[str] = []
    for block in content:
        if not isinstance(block, Mapping):
            continue
        block_type = block.get("type")
        if block_type == "toolCall":
            block_id = block.get("id")
            if isinstance(block_id, str) and block_id in failed_output_calls:
                continue
            text = _send_to_user_text(block)
        elif block_type == "text":
            raw_text = block.get("text")
            text = raw_text if isinstance(raw_text, str) else None
        else:
            text = None
        if isinstance(text, str) and text.strip():
            out.append(text)
    return out


def message_view_lines(
    message: Mapping[str, Any],
    mid: str,
    failed_output_calls: AbstractSet[str] | None = None,
) -> list[str]:
    """Return extraction-relevant TEACHER lines for a single message."""
    if message.get("role") != "assistant":
        return []
    failed = (
        failed_output_calls
        if failed_output_calls is not None
        else failed_output_call_ids([message])
    )
    return [
        f"TEACHER [{mid}] {text.strip()}"
        for text in user_facing_text_of(message.get("content"), failed)
    ]


def teacher_prose_blocks(messages: Sequence[Mapping[str, Any]]) -> list[str]:
    """Return plain trimmed teacher-prose blocks across a transcript in order."""
    failed = failed_output_call_ids(messages)
    out: list[str] = []
    for message in messages:
        if message.get("role") != "assistant":
            continue
        for text in user_facing_text_of(message.get("content"), failed):
            out.append(text.strip())
    return out


def view_tokens(lines: Sequence[str]) -> int:
    """Estimate tokens for message view lines using ceil(chars / 4)."""
    if not lines:
        return 0
    return math.ceil(len("\n".join(lines)) / 4)


def message_fingerprint(
    message: Mapping[str, Any],
    failed_output_calls: AbstractSet[str] | None = None,
) -> str:
    """Compute SHA-256 fingerprint matching LearnHarness JSON.stringify([role, lines])."""
    mid = str(message.get("id", ""))
    lines = message_view_lines(message, mid, failed_output_calls)
    payload = json.dumps([message.get("role"), lines], separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def coverage_slots(messages: Sequence[Mapping[str, Any]]) -> tuple[CoverageSlot, ...]:
    """Compute coverage slots for every message in a transcript."""
    failed = failed_output_call_ids(messages)
    slots: list[CoverageSlot] = []
    for message in messages:
        mid = str(message.get("id", ""))
        lines = message_view_lines(message, mid, failed)
        fp = message_fingerprint(message, failed)
        slots.append(
            CoverageSlot(
                message=message,
                message_id=mid,
                fp=fp,
                tokens=view_tokens(lines),
            )
        )
    return tuple(slots)


def covered_set(entries: Sequence[CoverageEntry], chat_id: str) -> frozenset[str]:
    """Return all covered message fingerprints recorded for chat_id."""
    return frozenset(entry.fp for entry in entries if entry.chat_id == chat_id)


def coverage_of(
    messages: Sequence[Mapping[str, Any]],
    entries: Sequence[CoverageEntry],
    chat_id: str,
) -> CoverageSummary:
    """Diff transcript slots against existing coverage entries for chat_id."""
    covered = covered_set(entries, chat_id)
    slots = coverage_slots(messages)
    uncovered: list[int] = []
    covered_tokens = 0
    uncovered_tokens = 0
    visible_count = 0

    for idx, slot in enumerate(slots):
        if slot.tokens == 0:
            continue
        visible_count += 1
        if slot.fp in covered:
            covered_tokens += slot.tokens
        else:
            uncovered.append(idx)
            uncovered_tokens += slot.tokens

    return CoverageSummary(
        slots=slots,
        uncovered=tuple(uncovered),
        covered_tokens=covered_tokens,
        uncovered_tokens=uncovered_tokens,
        covered_count=visible_count - len(uncovered),
        uncovered_count=len(uncovered),
    )


def batch_runs(
    slots: Sequence[CoverageSlot],
    uncovered: Sequence[int],
    budget: int,
) -> list[list[CoverageSlot]]:
    """Group uncovered slots into consecutive greedy token-budgeted batches."""
    if budget <= 0 or not uncovered:
        return []
    runs: list[list[CoverageSlot]] = []
    current: list[CoverageSlot] = []
    current_tokens = 0

    for idx in uncovered:
        slot = slots[idx]
        if current and current_tokens + slot.tokens > budget:
            runs.append(current)
            current = []
            current_tokens = 0
        current.append(slot)
        current_tokens += slot.tokens

    if current:
        runs.append(current)
    return runs


def batch_tag(batch: Sequence[CoverageSlot]) -> str:
    """Return the 12-hex-char deterministic tag for a batch of coverage slots."""
    digest = hashlib.sha256()
    for slot in batch:
        digest.update(slot.fp.encode("utf-8"))
    return digest.hexdigest()[:12]
