"""Three-stage GraphSteward extraction pipeline, single-flight guard, and idle sweep."""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

if __package__ and "." in __package__:
    from ..store.coverage import (
        CoverageSlot,
        batch_runs,
        coverage_of,
        failed_output_call_ids,
        message_view_lines,
    )
    from ..store.graph import get_graph, merge_findings
    from ..store.models import (
        AuditVerdicts,
        ChatRecord,
        CoverageEntry,
        EmissionStats,
        SessionFindings,
    )
    from ..store.repository import GraphStore, SessionStore
else:
    from store.coverage import (
        CoverageSlot,
        batch_runs,
        coverage_of,
        failed_output_call_ids,
        message_view_lines,
    )
    from store.graph import get_graph, merge_findings
    from store.models import (
        AuditVerdicts,
        ChatRecord,
        CoverageEntry,
        EmissionStats,
        SessionFindings,
    )
    from store.repository import GraphStore, SessionStore

from .candidates import has_any_candidates, prepare_auditor_candidates
from .errors import LlmStructuredError
from .models import ExtractionOutcome, StageUsage, StewardConfig, StructuredLlmClient
from .prompts import (
    AUDITOR_INSTRUCTIONS,
    EXTRACTOR_INSTRUCTIONS,
    build_auditor_user_text,
    build_extractor_user_text,
    source_digest,
)
from .schemas import AUDIT_VERDICTS_SCHEMA, SESSION_FINDINGS_SCHEMA
from .validate import (
    parse_audit_payload,
    parse_findings_payload,
    validate_audit_links,
    validate_findings_chains,
    validate_session_anchors,
)

logger = logging.getLogger(__name__)


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _utc_now_iso() -> str:
    return _utc_now().isoformat().replace("+00:00", "Z")


def _parse_iso(raw: str | None) -> datetime | None:
    if not raw or not isinstance(raw, str):
        return None
    try:
        normalized = raw.replace("Z", "+00:00")
        dt = datetime.fromisoformat(normalized)
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
    except ValueError:
        return None


def _default_thread_spawner(target: Callable[[], None], name: str) -> threading.Thread:
    try:
        from agent.memory_provider import spawn_context_thread  # type: ignore[import-not-found]

        return spawn_context_thread(target=target, name=name)
    except ImportError:
        thread = threading.Thread(target=target, name=name, daemon=True)
        thread.start()
        return thread


def _coerce_parsed_dict(parsed: dict[str, Any] | None, raw_text: str) -> dict[str, Any] | None:
    if isinstance(parsed, dict):
        return parsed
    if not raw_text or not raw_text.strip():
        return None
    try:
        loaded = json.loads(raw_text)
        return loaded if isinstance(loaded, dict) else None
    except ValueError:
        return None


class GraphSteward:
    """Orchestrates background Extractor -> Identity Auditor -> Deterministic Merger."""

    def __init__(
        self,
        session_store: SessionStore,
        graph_store: GraphStore,
        llm: StructuredLlmClient,
        *,
        config: StewardConfig | None = None,
        thread_spawner: Callable[[Callable[[], None], str], threading.Thread] | None = None,
    ) -> None:
        self.session_store = session_store
        self.graph_store = graph_store
        self.llm = llm
        self.config = config or StewardConfig()
        self._thread_spawner = thread_spawner or _default_thread_spawner
        self._in_flight_guard = threading.Lock()
        self._in_flight: set[str] = set()
        self._audit_merge_lock = threading.Lock()

    def _run_extractor_batch(
        self,
        *,
        chat_id: str,
        title: str,
        batch: Sequence[CoverageSlot],
        failed_calls: frozenset[str],
        existing_node_ids: frozenset[str],
        digest: str,
    ) -> tuple[SessionFindings | None, StageUsage, str | None]:
        batch_ids = frozenset(slot.message_id for slot in batch)
        batch_lines = [
            line
            for slot in batch
            for line in message_view_lines(slot.message, slot.message_id, failed_calls)
        ]
        base_prompt = build_extractor_user_text(batch_lines, title=title, digest=digest)
        prompt = base_prompt
        usage = StageUsage()
        last_error: str | None = None

        for _attempt in range(self.config.max_validation_retries + 1):
            try:
                res = self.llm.complete_structured(
                    instructions=EXTRACTOR_INSTRUCTIONS,
                    user_text=prompt,
                    json_schema=SESSION_FINDINGS_SCHEMA,
                    schema_name="session_findings",
                    purpose="learnharness_extract",
                    task=self.config.aux_task_key,
                )
            except LlmStructuredError as exc:
                last_error = str(exc)
                break
            except Exception as exc:
                last_error = f"Extractor LLM error: {exc}"
                break

            usage = usage.add(
                input_tokens=res.input_tokens,
                output_tokens=res.output_tokens,
                model=res.model,
            )
            payload = _coerce_parsed_dict(res.parsed, res.raw_text)
            findings, parse_err = parse_findings_payload(payload)
            if parse_err is not None or findings is None:
                last_error = parse_err or "Invalid Extractor JSON payload."
            else:
                anchor_err = validate_session_anchors(findings, batch_ids)
                if anchor_err is not None:
                    last_error = anchor_err
                else:
                    chain_err = validate_findings_chains(findings, existing_node_ids)
                    if chain_err is not None:
                        last_error = chain_err
                    else:
                        return findings, usage, None

            prompt = (
                f"{base_prompt}\n\n"
                f"VALIDATION ERROR FROM PREVIOUS ATTEMPT (fix and resubmit):\n{last_error}"
            )

        logger.warning("GraphSteward extractor failed for %s: %s", chat_id, last_error)
        return None, usage, last_error

    def _run_auditor(
        self,
        *,
        chat_id: str,
        findings: SessionFindings,
        existing_nodes: Sequence[Any],
    ) -> tuple[AuditVerdicts | None, StageUsage, str | None]:
        usage = StageUsage()
        if not findings.propositions or not existing_nodes:
            return AuditVerdicts(links=()), usage, None

        cand_map = prepare_auditor_candidates(
            existing_nodes,
            findings.propositions,
            top_k=self.config.auditor_top_k,
        )
        if not has_any_candidates(cand_map):
            return AuditVerdicts(links=()), usage, None

        finding_ids = frozenset(p.id for p in findings.propositions)
        existing_ids = frozenset(n.id for n in existing_nodes)
        base_prompt = build_auditor_user_text(findings, cand_map)
        prompt = base_prompt
        last_error: str | None = None

        for _attempt in range(self.config.max_validation_retries + 1):
            try:
                res = self.llm.complete_structured(
                    instructions=AUDITOR_INSTRUCTIONS,
                    user_text=prompt,
                    json_schema=AUDIT_VERDICTS_SCHEMA,
                    schema_name="audit_verdicts",
                    purpose="learnharness_audit",
                    task=self.config.aux_task_key,
                )
            except LlmStructuredError as exc:
                last_error = str(exc)
                break
            except Exception as exc:
                last_error = f"Auditor LLM error: {exc}"
                break

            usage = usage.add(
                input_tokens=res.input_tokens,
                output_tokens=res.output_tokens,
                model=res.model,
            )
            payload = _coerce_parsed_dict(res.parsed, res.raw_text)
            verdicts, parse_err = parse_audit_payload(payload)
            if parse_err is not None or verdicts is None:
                last_error = parse_err or "Invalid Auditor JSON payload."
            else:
                link_err = validate_audit_links(verdicts, finding_ids, existing_ids)
                if link_err is not None:
                    last_error = link_err
                else:
                    return verdicts, usage, None

            prompt = (
                f"{base_prompt}\n\n"
                f"VALIDATION ERROR FROM PREVIOUS ATTEMPT (fix and resubmit):\n{last_error}"
            )

        logger.warning("GraphSteward auditor failed for %s: %s", chat_id, last_error)
        return None, usage, last_error

    def _record_usage(
        self,
        chat_id: str,
        *,
        started_at: str,
        duration_ms: int,
        stats: EmissionStats,
        extractor_usage: StageUsage,
        auditor_usage: StageUsage,
    ) -> None:
        entry = {
            "startedAt": started_at,
            "at": _utc_now_iso(),
            "durationMs": duration_ms,
            "stats": {
                "nodes": stats.nodes,
                "chains": stats.chains,
                "droppedChains": stats.dropped_chains,
            },
            "stages": {
                "extractor": extractor_usage.to_dict(),
                "auditor": auditor_usage.to_dict(),
            },
        }

        def _append(record: ChatRecord) -> ChatRecord:
            if any(ex.get("startedAt") == started_at for ex in record.extractions):
                return record
            return ChatRecord(
                id=record.id,
                title=record.title,
                created_at=record.created_at,
                updated_at=record.updated_at,
                messages=record.messages,
                version=record.version,
                kind=record.kind,
                tree=record.tree,
                extractions=(*record.extractions, entry),
                hermes=record.hermes,
                extra=record.extra,
            )

        try:
            self.session_store.update_session(chat_id, _append)
        except Exception as exc:
            logger.debug("Non-fatal: could not record extraction usage for %s: %s", chat_id, exc)

    def extract_chat(self, chat_id: str) -> ExtractionOutcome:
        """Run uncovered-batch extraction for chat_id with single-flight and audit+merge locking."""
        if not self.config.enabled:
            return ExtractionOutcome(chat_id=chat_id, status="disabled")

        with self._in_flight_guard:
            if chat_id in self._in_flight:
                return ExtractionOutcome(chat_id=chat_id, status="skipped_in_flight")
            self._in_flight.add(chat_id)

        started_mono = time.monotonic()
        started_at = _utc_now_iso()
        total_ext = StageUsage()
        total_aud = StageUsage()
        batches_processed = 0
        nodes_added = 0
        chains_added = 0
        dropped_chains = 0

        try:
            record = self.session_store.get_session(chat_id)
            cov_entries = self.graph_store.read_coverage()
            cov = coverage_of(record.messages, cov_entries, chat_id)
            runs = batch_runs(cov.slots, cov.uncovered, self.config.chunk_token_budget)
            if not runs:
                return ExtractionOutcome(chat_id=chat_id, status="up_to_date")

            logger.info("GraphSteward start chat=%s batches=%d", chat_id, len(runs))
            failed_calls = failed_output_call_ids(record.messages)

            for batch in runs:
                graph = get_graph(self.graph_store)
                digest = source_digest(graph, chat_id)
                existing_ids = frozenset(n.id for n in graph.nodes)

                findings, ext_usage, ext_err = self._run_extractor_batch(
                    chat_id=chat_id,
                    title=record.title,
                    batch=batch,
                    failed_calls=failed_calls,
                    existing_node_ids=existing_ids,
                    digest=digest,
                )
                total_ext = StageUsage(
                    calls=total_ext.calls + ext_usage.calls,
                    input_tokens=total_ext.input_tokens + ext_usage.input_tokens,
                    output_tokens=total_ext.output_tokens + ext_usage.output_tokens,
                    model=ext_usage.model or total_ext.model,
                )
                if ext_err is not None or findings is None:
                    return ExtractionOutcome(
                        chat_id=chat_id,
                        status="failed",
                        batches_processed=batches_processed,
                        nodes_added=nodes_added,
                        chains_added=chains_added,
                        dropped_chains=dropped_chains,
                        error=ext_err,
                        extractor_usage=total_ext,
                        auditor_usage=total_aud,
                    )

                folded_at = _utc_now_iso()
                batch_coverage = [
                    CoverageEntry(
                        chat_id=chat_id,
                        message_id=slot.message_id,
                        fp=slot.fp,
                        tokens=slot.tokens,
                        extracted_at=folded_at,
                    )
                    for slot in batch
                ]

                if not findings.propositions and not findings.chains:
                    stats = merge_findings(
                        chat_id,
                        findings,
                        AuditVerdicts(links=()),
                        self.graph_store,
                        folded_at=folded_at,
                        coverage=batch_coverage,
                        now_iso=folded_at,
                    )
                    batches_processed += 1
                    continue

                with self._audit_merge_lock, self.graph_store.lock():
                    live_graph = get_graph(self.graph_store)
                    verdicts, aud_usage, aud_err = self._run_auditor(
                        chat_id=chat_id,
                        findings=findings,
                        existing_nodes=live_graph.nodes,
                    )
                    total_aud = StageUsage(
                        calls=total_aud.calls + aud_usage.calls,
                        input_tokens=total_aud.input_tokens + aud_usage.input_tokens,
                        output_tokens=total_aud.output_tokens + aud_usage.output_tokens,
                        model=aud_usage.model or total_aud.model,
                    )
                    if aud_err is not None or verdicts is None:
                        return ExtractionOutcome(
                            chat_id=chat_id,
                            status="failed",
                            batches_processed=batches_processed,
                            nodes_added=nodes_added,
                            chains_added=chains_added,
                            dropped_chains=dropped_chains,
                            error=aud_err,
                            extractor_usage=total_ext,
                            auditor_usage=total_aud,
                        )

                    stats = merge_findings(
                        chat_id,
                        findings,
                        verdicts,
                        self.graph_store,
                        folded_at=folded_at,
                        coverage=batch_coverage,
                        now_iso=folded_at,
                    )

                batches_processed += 1
                nodes_added += stats.nodes
                chains_added += stats.chains
                dropped_chains += stats.dropped_chains
                logger.info(
                    "GraphSteward batch_merged chat=%s nodes=%d chains=%d dropped=%d",
                    chat_id,
                    stats.nodes,
                    stats.chains,
                    stats.dropped_chains,
                )

            duration_ms = int((time.monotonic() - started_mono) * 1000)
            self._record_usage(
                chat_id,
                started_at=started_at,
                duration_ms=duration_ms,
                stats=EmissionStats(
                    nodes=nodes_added,
                    chains=chains_added,
                    dropped_chains=dropped_chains,
                ),
                extractor_usage=total_ext,
                auditor_usage=total_aud,
            )
            return ExtractionOutcome(
                chat_id=chat_id,
                status="extracted",
                batches_processed=batches_processed,
                nodes_added=nodes_added,
                chains_added=chains_added,
                dropped_chains=dropped_chains,
                extractor_usage=total_ext,
                auditor_usage=total_aud,
            )
        except Exception as exc:
            logger.exception("GraphSteward failed for %s: %s", chat_id, exc)
            return ExtractionOutcome(
                chat_id=chat_id,
                status="failed",
                batches_processed=batches_processed,
                nodes_added=nodes_added,
                chains_added=chains_added,
                dropped_chains=dropped_chains,
                error=str(exc),
                extractor_usage=total_ext,
                auditor_usage=total_aud,
            )
        finally:
            with self._in_flight_guard:
                self._in_flight.discard(chat_id)

    def trigger_background(self, chat_id: str) -> bool:
        """Spawn a non-blocking background worker for chat_id; returns False if disabled or in-flight."""
        if not self.config.enabled:
            return False
        with self._in_flight_guard:
            if chat_id in self._in_flight:
                return False

        def _worker() -> None:
            try:
                self.extract_chat(chat_id)
            except Exception as exc:
                logger.warning("Background GraphSteward failed for %s: %s", chat_id, exc)

        self._thread_spawner(_worker, f"learnharness-steward-{chat_id}")
        return True

    def sweep_uncovered_sessions(self, *, now: datetime | None = None) -> list[ExtractionOutcome]:
        """Idle catch-up sweep: extract paused/completed/stale chats with uncovered teacher prose."""
        if not self.config.enabled:
            return []

        ref_now = now or _utc_now()
        active_cutoff = ref_now - timedelta(hours=self.config.idle_min_idle_hours)
        cov_entries = self.graph_store.read_coverage()
        outcomes: list[ExtractionOutcome] = []

        for record in self.session_store.list_chat_records():
            if len(outcomes) >= self.config.max_idle_chats_per_sweep:
                break
            if record.hermes is not None and record.hermes.status == "active":
                updated_dt = _parse_iso(record.updated_at)
                if updated_dt is not None and updated_dt > active_cutoff:
                    continue
            cov = coverage_of(record.messages, cov_entries, record.id)
            if cov.uncovered_count == 0:
                continue
            outcomes.append(self.extract_chat(record.id))

        return outcomes
