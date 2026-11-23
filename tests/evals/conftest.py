"""Fixtures and deterministic helpers for Layer 3 AI-simulated learner evals."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from harness.runtime import LearnHarnessPlugin
from ingestion.models import IngestedSource
from steward.models import StewardConfig, StructuredCallResult
from steward.pipeline import GraphSteward
from tests.harness.conftest import FakeContext


def make_eval_ingest_fn() -> Any:
    def _ingest(raw_input: str, **_kwargs: Any) -> IngestedSource:
        kind = (
            "youtube"
            if "youtu" in raw_input
            else ("url" if raw_input.startswith("http") else "topic")
        )
        return IngestedSource(
            kind=kind,  # type: ignore[arg-type]
            ref=raw_input,
            title=raw_input,
            user_focus="",
            full_text=f"Reference material for {raw_input}.",
            excerpt=f"Reference material for {raw_input}.",
            truncated=False,
            char_count=len(raw_input) + 24,
            language="en",
            fetched_at="2026-11-23T07:00:00Z",
            status="ok",
            warning=None,
        )

    return _ingest


class ScriptedStewardLlm:
    """Deterministic StructuredLlmClient that anchors one proposition to the latest teacher prose."""

    def __init__(self, prop_name: str, prop_statement: str) -> None:
        self._prop_name = prop_name
        self._prop_statement = prop_statement

    def complete_structured(
        self, *, schema_name: str, user_text: str, **_kwargs: Any
    ) -> StructuredCallResult:
        if schema_name == "session_findings":
            msg_id = "msg_fallback"
            for line in user_text.splitlines():
                if line.startswith("TEACHER ["):
                    end = line.find("]")
                    if end > len("TEACHER ["):
                        msg_id = line[len("TEACHER [") : end]
            return StructuredCallResult(
                parsed={
                    "propositions": [
                        {
                            "id": "p1",
                            "name": self._prop_name,
                            "statement": self._prop_statement,
                            "aliases": [],
                            "messageId": msg_id,
                        }
                    ],
                    "chains": [],
                },
                raw_text="",
                model="mock-steward",
            )
        return StructuredCallResult(parsed={"links": []}, raw_text="", model="mock-steward")


def make_eval_plugin(
    tmp_path: Path,
    *,
    prop_name: str = "Core Concept",
    prop_statement: str = "Core derived principle from the lesson.",
) -> tuple[LearnHarnessPlugin, GraphSteward, Path]:
    data_dir = tmp_path / "eval_data"
    ctx = FakeContext(config={"data_dir": str(data_dir)})
    llm = ScriptedStewardLlm(prop_name, prop_statement)
    plugin = LearnHarnessPlugin(ctx, llm_client=llm, ingest_fn=make_eval_ingest_fn())
    plugin.register_all()
    sessions, graph_store, _ = plugin.get_stores()
    steward = GraphSteward(sessions, graph_store, llm, config=StewardConfig())
    return plugin, steward, data_dir
