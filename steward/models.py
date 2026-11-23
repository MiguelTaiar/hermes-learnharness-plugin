"""Data models and LLM client protocol for the LearnHarness graph steward."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol


@dataclass(frozen=True, slots=True)
class StructuredCallResult:
    parsed: dict[str, Any] | None
    raw_text: str
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0


class StructuredLlmClient(Protocol):
    """Host-agnostic structured LLM completion contract."""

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
    ) -> StructuredCallResult: ...


@dataclass(frozen=True, slots=True)
class StewardConfig:
    aux_task_key: str = "learnharness_graph_steward"
    chunk_token_budget: int = 4096
    max_validation_retries: int = 2
    auditor_top_k: int = 5
    idle_interval_hours: float = 2.0
    idle_min_idle_hours: float = 0.5
    max_idle_chats_per_sweep: int = 5
    enabled: bool = True


@dataclass(frozen=True, slots=True)
class CandidateMatch:
    node_id: str
    score: float
    name: str
    statement: str
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class StageUsage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""

    def add(self, *, input_tokens: int = 0, output_tokens: int = 0, model: str = "") -> StageUsage:
        return StageUsage(
            calls=self.calls + 1,
            input_tokens=self.input_tokens + input_tokens,
            output_tokens=self.output_tokens + output_tokens,
            model=model or self.model,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "inputTokens": self.input_tokens,
            "outputTokens": self.output_tokens,
            "model": self.model,
        }


@dataclass(frozen=True, slots=True)
class ExtractionOutcome:
    chat_id: str
    status: Literal["extracted", "up_to_date", "skipped_in_flight", "disabled", "failed"]
    batches_processed: int = 0
    nodes_added: int = 0
    chains_added: int = 0
    dropped_chains: int = 0
    error: str | None = None
    extractor_usage: StageUsage = field(default_factory=StageUsage)
    auditor_usage: StageUsage = field(default_factory=StageUsage)
