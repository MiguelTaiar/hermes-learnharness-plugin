"""Shared fixtures and scripted FakeLlmClient for graph-steward tests."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from steward.models import StructuredCallResult
from store import GraphStore, SessionStore


@dataclass(frozen=True, slots=True)
class RecordedLlmCall:
    schema_name: str
    purpose: str
    task: str | None
    instructions: str
    user_text: str


class ScriptedLlmClient:
    """Thread-safe scripted StructuredLlmClient for offline tests."""

    def __init__(
        self,
        responder: Callable[[RecordedLlmCall], StructuredCallResult] | list[StructuredCallResult],
    ) -> None:
        self._lock = threading.Lock()
        self.calls: list[RecordedLlmCall] = []
        self._responder = responder if callable(responder) else None
        self._queue = list(responder) if not callable(responder) else []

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
        call = RecordedLlmCall(
            schema_name=schema_name,
            purpose=purpose,
            task=task,
            instructions=instructions,
            user_text=user_text,
        )
        with self._lock:
            self.calls.append(call)
            if self._responder is None:
                if not self._queue:
                    raise AssertionError(f"Unexpected LLM call #{len(self.calls)}: {schema_name}")
                return self._queue.pop(0)
        return self._responder(call)


def json_result(payload: dict[str, Any], *, model: str = "test-model") -> StructuredCallResult:
    return StructuredCallResult(
        parsed=payload,
        raw_text=json.dumps(payload),
        model=model,
        input_tokens=100,
        output_tokens=40,
    )


@pytest.fixture
def stores(tmp_path: Path) -> tuple[SessionStore, GraphStore]:
    data_dir = tmp_path / "lh-data"
    return SessionStore(data_dir), GraphStore(data_dir)
