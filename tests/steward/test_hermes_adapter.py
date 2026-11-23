"""Tests for HermesLlmAdapter, thread spawner, and Hermes aux/idle task registration."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

import pytest

from steward import (
    AUDIT_VERDICTS_SCHEMA,
    GraphSteward,
    HermesLlmAdapter,
    LlmStructuredError,
    StewardConfig,
    register_with_hermes,
    spawn_hermes_thread,
)
from store import GraphStore, SessionStore
from tests.steward.conftest import ScriptedLlmClient, json_result


@dataclass
class _FakeUsage:
    input_tokens: int = 120
    output_tokens: int = 45


@dataclass
class _FakeResult:
    text: str
    parsed: dict[str, Any] | None
    model: str = "gemini-2.5-flash"
    usage: _FakeUsage = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.usage is None:
            self.usage = _FakeUsage()


class _FakeHermesLlm:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[dict[str, Any]] = []

    def complete_structured(self, **kwargs: Any) -> _FakeResult:
        self.calls.append(kwargs)
        if self.fail:
            raise PermissionError("Plugin trust denied")
        return _FakeResult(text='{"links": []}', parsed=None)


class _FakePluginContext:
    def __init__(self) -> None:
        self.aux_tasks: list[dict[str, Any]] = []
        self.idle_tasks: list[dict[str, Any]] = []

    def register_auxiliary_task(self, key: str, **kwargs: Any) -> None:
        self.aux_tasks.append({"key": key, **kwargs})

    def register_idle_task(self, name: str, fn: Any, **kwargs: Any) -> None:
        self.idle_tasks.append({"name": name, "fn": fn, **kwargs})


def test_hermes_llm_adapter_forwards_args_and_translates_errors() -> None:
    fake_llm = _FakeHermesLlm()
    adapter = HermesLlmAdapter(fake_llm)
    res = adapter.complete_structured(
        instructions="Audit",
        user_text="{}",
        json_schema=AUDIT_VERDICTS_SCHEMA,
        schema_name="audit_verdicts",
        purpose="learnharness_audit",
        task="learnharness_graph_steward",
    )
    assert res.parsed == {"links": []}
    assert res.model == "gemini-2.5-flash"
    assert res.input_tokens == 120
    assert res.output_tokens == 45
    assert fake_llm.calls[0]["input"] == [{"type": "text", "text": "{}"}]
    assert fake_llm.calls[0]["json_mode"] is True
    assert fake_llm.calls[0]["task"] == "learnharness_graph_steward"

    failing_adapter = HermesLlmAdapter(_FakeHermesLlm(fail=True))
    with pytest.raises(LlmStructuredError, match="Plugin trust denied"):
        failing_adapter.complete_structured(
            instructions="Audit",
            user_text="{}",
            json_schema=AUDIT_VERDICTS_SCHEMA,
            schema_name="audit_verdicts",
            purpose="learnharness_audit",
        )


def test_register_with_hermes_and_spawn_thread(stores: tuple[SessionStore, GraphStore]) -> None:
    sessions, graph_store = stores
    sessions.create_session(
        "Paused Session",
        messages=[
            {
                "id": "m1",
                "role": "assistant",
                "content": [{"type": "text", "text": "Only logistics here."}],
                "timestamp": 1000,
            }
        ],
    )
    steward = GraphSteward(
        sessions,
        graph_store,
        ScriptedLlmClient([json_result({"propositions": [], "chains": []})]),
        config=StewardConfig(),
    )
    ctx = _FakePluginContext()
    register_with_hermes(ctx, steward)

    assert len(ctx.aux_tasks) == 1
    assert ctx.aux_tasks[0]["key"] == "learnharness_graph_steward"
    assert len(ctx.idle_tasks) == 1
    assert ctx.idle_tasks[0]["name"] == "graph-steward"

    summary = ctx.idle_tasks[0]["fn"](object())
    assert summary == "extracted=1/1 nodes=+0 chains=+0"

    ran = threading.Event()
    t = spawn_hermes_thread(ran.set, "test-thread")
    t.join(timeout=2)
    assert ran.is_set()
