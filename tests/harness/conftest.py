"""Shared test fixtures for the phase-engine harness suite."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from ingestion.models import IngestedSource
from store.repository import GraphStore, IndexStore, SessionStore


@dataclass
class FakeContext:
    """Minimal in-memory PluginContext double for deterministic unit tests."""

    config: dict[str, Any] = field(default_factory=dict)
    tools: dict[str, dict[str, Any]] = field(default_factory=dict)
    hooks: dict[str, list[Any]] = field(default_factory=dict)
    commands: dict[str, dict[str, Any]] = field(default_factory=dict)
    skills: dict[str, dict[str, Any]] = field(default_factory=dict)
    aux_tasks: dict[str, dict[str, Any]] = field(default_factory=dict)
    idle_tasks: dict[str, dict[str, Any]] = field(default_factory=dict)
    injected_messages: list[dict[str, Any]] = field(default_factory=list)
    inject_returns: bool = True
    llm: Any = None

    def get_config(self, key: str, default: Any = None) -> Any:
        return self.config.get(key, default)

    def register_tool(
        self,
        name: str,
        toolset: str,
        schema: dict[str, Any],
        handler: Any,
        **kwargs: Any,
    ) -> None:
        self.tools[name] = {
            "toolset": toolset,
            "schema": schema,
            "handler": handler,
            **kwargs,
        }

    def register_hook(self, hook_name: str, callback: Any, *, hold_stream: bool = False) -> None:
        assert hold_stream is False
        self.hooks.setdefault(hook_name, []).append(callback)

    def register_command(self, name: str, handler: Any, **kwargs: Any) -> None:
        self.commands[name] = {"handler": handler, **kwargs}

    def register_skill(self, name: str, path: Path, **kwargs: Any) -> None:
        self.skills[name] = {"path": Path(path), **kwargs}

    def register_auxiliary_task(self, key: str, **kwargs: Any) -> None:
        self.aux_tasks[key] = dict(kwargs)

    def register_idle_task(self, name: str, fn: Any, **kwargs: Any) -> None:
        self.idle_tasks[name] = {"fn": fn, **kwargs}

    def inject_message(
        self,
        content: str,
        role: str = "user",
        *,
        session_key: str | None = None,
        origin: dict[str, Any] | None = None,
    ) -> bool:
        if session_key and origin is not None:
            return False
        self.injected_messages.append(
            {
                "content": content,
                "role": role,
                "session_key": session_key,
                "origin": origin,
            }
        )
        return self.inject_returns

    def redact_text(self, text: str, *, force: bool = False) -> str:
        del force
        return text.replace("sk-secret-token", "«redacted:sk-…»")


class FakeToolRuntime:
    """Lightweight runtime double for testing tools and hooks in isolation."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.sessions = SessionStore(data_dir)
        self.graph = GraphStore(data_dir)
        self.index = IndexStore(data_dir, self.sessions)
        self.triggered_extractions: list[str] = []
        self.ingest_error: Exception | None = None

    def get_stores(self) -> tuple[SessionStore, GraphStore, IndexStore]:
        return self.sessions, self.graph, self.index

    def ingest_source(self, raw_input: str) -> IngestedSource:
        if self.ingest_error is not None:
            raise self.ingest_error
        return IngestedSource(
            kind="topic",
            ref=raw_input,
            title=raw_input,
            user_focus="",
            full_text=f"Background notes for {raw_input}.",
            excerpt=f"Background notes for {raw_input}.",
            truncated=False,
            char_count=len(raw_input) + 22,
            language="en",
            fetched_at="2026-11-22T12:00:00Z",
            status="ok",
            warning=None,
        )

    def trigger_extraction(self, chat_id: str) -> bool:
        self.triggered_extractions.append(chat_id)
        return True

    def redact_text(self, text: str, *, force: bool = False) -> str:
        del force
        return text.replace("sk-secret-token", "«redacted:sk-…»")


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    return tmp_path / "learnharness-data"


@pytest.fixture
def tool_runtime(data_dir: Path) -> FakeToolRuntime:
    return FakeToolRuntime(data_dir)
