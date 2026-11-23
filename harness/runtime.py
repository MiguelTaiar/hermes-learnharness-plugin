"""LearnHarnessPlugin runtime coordinator binding Hermes ctx, store, ingestion, steward, hooks, and tools."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

if __package__ and "." in __package__:
    from ..ingestion.models import IngestedSource, IngestionConfig
    from ..ingestion.pipeline import ingest as default_ingest
    from ..steward.hermes_adapter import HermesLlmAdapter, spawn_hermes_thread
    from ..steward.models import StewardConfig
    from ..steward.pipeline import GraphSteward
    from ..store.paths import resolve_data_dir as store_resolve_data_dir
    from ..store.repository import GraphStore, IndexStore, SessionStore
    from .commands import handle_learn_command
    from .hooks import LearnHarnessHooks
    from .schemas import TOOL_SCHEMAS
    from .tools import build_tool_handlers
else:
    from harness.commands import handle_learn_command
    from harness.hooks import LearnHarnessHooks
    from harness.schemas import TOOL_SCHEMAS
    from harness.tools import build_tool_handlers
    from ingestion.models import IngestedSource, IngestionConfig
    from ingestion.pipeline import ingest as default_ingest
    from steward.hermes_adapter import HermesLlmAdapter, spawn_hermes_thread
    from steward.models import StewardConfig
    from steward.pipeline import GraphSteward
    from store.paths import resolve_data_dir as store_resolve_data_dir
    from store.repository import GraphStore, IndexStore, SessionStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class HarnessConfig:
    """Lazy-evaluated runtime configuration matching plugin.yaml config_schema."""

    data_dir: str = ""
    graph_extraction_enabled: bool = True
    preferred_languages: tuple[str, ...] = ("en",)
    max_inline_chars: int = 8000
    chunk_token_budget: int = 4096


def _coerce_bool(val: Any, default: bool) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no"):
            return False
    return default


def _coerce_int(val: Any, default: int, *, minimum: int = 1) -> int:
    try:
        parsed = int(val)
        return max(minimum, parsed)
    except (TypeError, ValueError):
        return default


def _coerce_langs(val: Any, default: tuple[str, ...]) -> tuple[str, ...]:
    if isinstance(val, (list, tuple)):
        cleaned = tuple(str(x).strip() for x in val if str(x).strip())
        return cleaned or default
    if isinstance(val, str) and val.strip():
        cleaned = tuple(part.strip() for part in val.split(",") if part.strip())
        return cleaned or default
    return default


class LearnHarnessPlugin:
    """Coordinates store, ingestion, graph steward, tools, hooks, and /learn command."""

    def __init__(
        self,
        ctx: Any,
        *,
        llm_client: Any = None,
        ingest_fn: Callable[..., IngestedSource] | None = None,
        thread_spawner: Callable[[Callable[[], None], str], threading.Thread] | None = None,
    ) -> None:
        self.ctx = ctx
        self._llm_client = llm_client
        self._ingest_fn = ingest_fn or default_ingest
        self._thread_spawner = thread_spawner or spawn_hermes_thread
        self._steward_lock = threading.Lock()
        self._stewards_by_dir: dict[Path, GraphSteward] = {}
        self.hooks = LearnHarnessHooks(self)
        self.tool_handlers = build_tool_handlers(self)

    def load_config(self) -> HarnessConfig:
        """Read plugin settings lazily from ctx.get_config (never caches data_dir)."""
        data_dir = str(self.ctx.get_config("data_dir", "") or "").strip()
        enabled = _coerce_bool(self.ctx.get_config("graph_extraction_enabled", True), True)
        langs = _coerce_langs(self.ctx.get_config("preferred_languages", ["en"]), ("en",))
        max_inline = _coerce_int(self.ctx.get_config("max_inline_chars", 8000), 8000, minimum=500)
        chunk_budget = _coerce_int(
            self.ctx.get_config("chunk_token_budget", 4096), 4096, minimum=256
        )
        return HarnessConfig(
            data_dir=data_dir,
            graph_extraction_enabled=enabled,
            preferred_languages=langs,
            max_inline_chars=max_inline,
            chunk_token_budget=chunk_budget,
        )

    def resolve_data_dir(self) -> Path:
        cfg = self.load_config()
        return store_resolve_data_dir(cfg.data_dir)

    def get_stores(self) -> tuple[SessionStore, GraphStore, IndexStore]:
        root = self.resolve_data_dir()
        sessions = SessionStore(root)
        graph = GraphStore(root)
        index = IndexStore(root, sessions)
        return sessions, graph, index

    def get_steward(self) -> GraphSteward:
        cfg = self.load_config()
        root = store_resolve_data_dir(cfg.data_dir)
        steward_cfg = StewardConfig(
            enabled=cfg.graph_extraction_enabled,
            chunk_token_budget=cfg.chunk_token_budget,
        )
        with self._steward_lock:
            steward = self._stewards_by_dir.get(root)
            if steward is None:
                sessions = SessionStore(root)
                graph = GraphStore(root)
                llm = self._llm_client or HermesLlmAdapter(self.ctx.llm)
                steward = GraphSteward(
                    sessions,
                    graph,
                    llm,
                    config=steward_cfg,
                    thread_spawner=self._thread_spawner,
                )
                self._stewards_by_dir[root] = steward
            else:
                steward.config = steward_cfg
            return steward

    def ingest_source(self, raw_input: str) -> IngestedSource:
        cfg = self.load_config()
        ing_cfg = IngestionConfig(
            max_inline_chars=cfg.max_inline_chars,
            preferred_languages=cfg.preferred_languages,
        )
        return self._ingest_fn(raw_input, config=ing_cfg)

    def trigger_extraction(self, chat_id: str) -> bool:
        try:
            return self.get_steward().trigger_background(chat_id)
        except Exception as exc:
            logger.warning("LearnHarness trigger_extraction failed (non-fatal): %s", exc)
            return False

    def redact_text(self, text: str, *, force: bool = False) -> str:
        redact_fn = getattr(self.ctx, "redact_text", None)
        if callable(redact_fn):
            try:
                return str(redact_fn(text, force=force))
            except Exception:
                return text
        return text

    def inject_message(
        self,
        content: str,
        *,
        session_key: str | None = None,
        origin: Mapping[str, Any] | None = None,
    ) -> bool:
        inject_fn = getattr(self.ctx, "inject_message", None)
        if not callable(inject_fn):
            return False
        try:
            if session_key:
                return bool(inject_fn(content, role="user", session_key=session_key))
            if origin is not None:
                return bool(inject_fn(content, role="user", origin=origin))
            return bool(inject_fn(content, role="user"))
        except Exception as exc:
            logger.debug("LearnHarness inject_message failed (fallback to ready card): %s", exc)
            return False

    def handle_command(self, raw_args: str, **kwargs: Any) -> str:
        return handle_learn_command(self, raw_args, **kwargs)

    def register_all(self) -> None:
        """Register all tools, hooks, /learn command, skill, and steward tasks with Hermes."""
        for name, schema in TOOL_SCHEMAS.items():
            self.ctx.register_tool(
                name=name,
                toolset="learnharness",
                schema=schema,
                handler=self.tool_handlers[name],
                description=schema["description"],
            )

        for hook_name, callback in self.hooks.hooks_map().items():
            self.ctx.register_hook(hook_name, callback)

        def _learn_cmd(
            raw_args: str,
            *,
            source: Any = None,
            session_id: str | None = None,
            session_key: str | None = None,
            platform: str | None = None,
        ) -> str:
            return handle_learn_command(
                self,
                raw_args,
                source=source,
                session_id=session_id,
                session_key=session_key,
                platform=platform,
            )

        self.ctx.register_command(
            "learn",
            _learn_cmd,
            description="Start, resume, or manage LearnHarness lessons",
            args_hint="<topic|url|resume|status|pause|end|list|graph>",
        )

        skill_path = Path(__file__).resolve().parent.parent / "skills" / "learnharness" / "SKILL.md"
        if skill_path.is_file():
            self.ctx.register_skill(
                "learnharness",
                skill_path,
                description="Structured LearnHarness teaching methodology and Knowledge Graph workflow",
            )

        self.ctx.register_auxiliary_task(
            "learnharness_graph_steward",
            display_name="LearnHarness Graph Steward",
            description=(
                "Extract core propositions and reasoning chains from completed teaching "
                "sessions into the Knowledge Graph."
            ),
        )

        def _idle_sweep(_run: Any) -> str | None:
            steward = self.get_steward()
            if not steward.config.enabled:
                return None
            try:
                outcomes = steward.sweep_uncovered_sessions()
            except Exception as exc:
                logger.warning("LearnHarness idle sweep failed (non-fatal): %s", exc)
                return f"error: {exc}"
            if not outcomes:
                return None
            extracted = sum(1 for o in outcomes if o.status == "extracted")
            nodes = sum(o.nodes_added for o in outcomes)
            chains = sum(o.chains_added for o in outcomes)
            return f"extracted={extracted}/{len(outcomes)} nodes=+{nodes} chains=+{chains}"

        self.ctx.register_idle_task(
            "graph-steward",
            _idle_sweep,
            interval_hours=2.0,
            min_idle_hours=0.5,
        )
