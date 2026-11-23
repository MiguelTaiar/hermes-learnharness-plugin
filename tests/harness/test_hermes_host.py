"""Layer 2 Hermes host conformance, manifest parity, private-import audit, and v1 compat tests."""

from __future__ import annotations

import ast
import inspect
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from harness.runtime import LearnHarnessPlugin
from steward.models import StructuredCallResult
from steward.pipeline import GraphSteward
from store.plan import derive_plan_statuses
from tests.harness.conftest import FakeContext

REPO_ROOT = Path(__file__).resolve().parents[2]
HERMES_AGENT_ROOT = Path("/Users/migueltaiar/Repos/hermes-agent")
LEARNHARNESS_SCRIPTS = Path("/Users/migueltaiar/Repos/learnharness/skills/learnharness/scripts")

_PROBE_SCRIPT = r"""
import importlib.util
import json
import os
import sys
import types
from pathlib import Path

plugin_dir = sys.argv[1]
sentinel = sys.argv[2]

recorded = {
    "tools": [],
    "hooks": [],
    "hold_stream_hooks": [],
    "commands": [],
    "skills": [],
    "aux_tasks": [],
    "idle_tasks": [],
}

class RecordingContext:
    plugin_id = "learnharness"

    def get_config(self, key, default=None):
        return default

    def register_tool(self, name, *args, **kwargs):
        recorded["tools"].append(str(name))

    def register_hook(self, hook_name, callback, *, hold_stream=False):
        recorded["hooks"].append(str(hook_name))
        if hold_stream:
            recorded["hold_stream_hooks"].append(str(hook_name))

    def register_command(self, name, *args, **kwargs):
        recorded["commands"].append(str(name))

    def register_skill(self, name, path, *args, **kwargs):
        recorded["skills"].append({"name": str(name), "exists": Path(path).is_file()})

    def register_auxiliary_task(self, key, **kwargs):
        recorded["aux_tasks"].append(str(key))

    def register_idle_task(self, name, fn, **kwargs):
        recorded["idle_tasks"].append(str(name))

ns = types.ModuleType("hermes_plugins")
ns.__path__ = []
sys.modules["hermes_plugins"] = ns

spec = importlib.util.spec_from_file_location(
    "hermes_plugins.learnharness",
    plugin_dir + "/__init__.py",
    submodule_search_locations=[plugin_dir],
)
module = importlib.util.module_from_spec(spec)
module.__package__ = "hermes_plugins.learnharness"
module.__path__ = [plugin_dir]
sys.modules[spec.name] = module
spec.loader.exec_module(module)
module.register(RecordingContext())
print(sentinel + json.dumps(recorded))
"""


def _parse_simple_manifest(path: Path) -> dict[str, Any]:
    """Minimal YAML parser fallback when PyYAML/ruamel is absent, plus exact list/map extraction."""
    try:
        import yaml  # type: ignore[import-not-found]

        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except ImportError:
        pass

    lines = path.read_text(encoding="utf-8").splitlines()
    data: dict[str, Any] = {}
    current_key: str | None = None
    current_sub: str | None = None
    for raw in lines:
        if not raw.strip() or raw.strip().startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        stripped = raw.strip()
        if indent == 0 and ":" in stripped:
            k, v = stripped.split(":", 1)
            k = k.strip()
            v = v.strip()
            current_key = k
            current_sub = None
            if v == "[]":
                data[k] = []
            elif v == "":
                data[k] = {}
            elif v.isdigit():
                data[k] = int(v)
            else:
                data[k] = v.strip('"').strip("'")
        elif indent == 2 and current_key is not None:
            if stripped.startswith("- "):
                if not isinstance(data[current_key], list):
                    data[current_key] = []
                data[current_key].append(stripped[2:].strip())
            elif ":" in stripped:
                subk, subv = stripped.split(":", 1)
                subk = subk.strip()
                current_sub = subk
                if isinstance(data[current_key], dict):
                    data[current_key][subk] = {} if not subv.strip() else subv.strip()
        elif indent == 4 and current_key == "config_schema" and current_sub and ":" in stripped:
            fk, fv = stripped.split(":", 1)
            data["config_schema"][current_sub][fk.strip()] = fv.strip().strip('"')
    return data


def test_isolated_subprocess_probe_matches_manifest_exactly(tmp_path: Path) -> None:
    manifest = _parse_simple_manifest(REPO_ROOT / "plugin.yaml")
    assert manifest["manifest_version"] == 2
    assert manifest["api_version"] == 1
    assert manifest["name"] == "learnharness"
    assert manifest["kind"] == "standalone"
    assert manifest["capabilities"] == []
    assert set(manifest["config_schema"].keys()) == {
        "data_dir",
        "graph_extraction_enabled",
        "preferred_languages",
        "max_inline_chars",
        "chunk_token_budget",
    }

    env = dict(os.environ)
    env["HERMES_HOME"] = str(tmp_path / "hermes_home")
    env.pop("PYTHONPATH", None)

    proc = subprocess.run(
        [sys.executable, "-P", "-c", _PROBE_SCRIPT, str(REPO_ROOT), "PROBE_JSON:"],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Probe failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"

    payload_line = next(line for line in proc.stdout.splitlines() if line.startswith("PROBE_JSON:"))
    recorded = json.loads(payload_line[len("PROBE_JSON:") :])

    assert set(recorded["tools"]) == set(manifest["provides_tools"])
    assert len(recorded["tools"]) == 9
    assert set(recorded["hooks"]) == set(manifest["provides_hooks"])
    assert len(recorded["hooks"]) == 7
    assert recorded["hold_stream_hooks"] == []
    assert recorded["commands"] == ["learn"]
    assert recorded["skills"] == [{"name": "learnharness", "exists": True}]
    assert recorded["aux_tasks"] == ["learnharness_graph_steward"]
    assert recorded["idle_tasks"] == ["graph-steward"]


def test_static_public_api_and_no_core_override_audit() -> None:
    api_json = HERMES_AGENT_ROOT / "hermes_cli" / "data" / "plugin_api.json"
    if api_json.is_file():
        api_data = json.loads(api_json.read_text(encoding="utf-8"))
        allowed_entries = {e for g in api_data["groups"] for e in g["entries"]}
    else:
        allowed_entries = {
            "plugins.plugin_storage",
            "tools.url_safety:is_safe_url",
            "tools.url_safety:create_ssrf_safe_client",
            "agent.memory_provider",
        }

    hermes_prefixes = {
        "agent",
        "gateway",
        "hermes_cli",
        "hermes_constants",
        "hermes_state",
        "plugins",
        "tools",
    }
    py_files = [
        REPO_ROOT / "__init__.py",
        *(REPO_ROOT / "store").glob("*.py"),
        *(REPO_ROOT / "ingestion").glob("*.py"),
        *(REPO_ROOT / "steward").glob("*.py"),
        *(REPO_ROOT / "harness").glob("*.py"),
    ]

    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                top = node.module.split(".")[0]
                if top in hermes_prefixes:
                    for alias in node.names:
                        qualified = f"{node.module}:{alias.name}"
                        assert node.module in allowed_entries or qualified in allowed_entries, (
                            f"Disallowed Hermes import in {path.name}: {qualified}"
                        )
            elif isinstance(node, ast.Subscript) and ast.unparse(node.value) == "sys.modules":
                assert not isinstance(node.ctx, ast.Store), f"sys.modules mutation in {path.name}"


def test_hook_kwargs_and_command_signature_conformance(tmp_path: Path) -> None:
    ctx = FakeContext(config={"data_dir": str(tmp_path / "data")})
    plugin = LearnHarnessPlugin(ctx)
    plugin.register_all()

    for hook_name, callbacks in ctx.hooks.items():
        for cb in callbacks:
            sig = inspect.signature(cb)
            assert any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()), (
                f"Hook {hook_name} callback must accept **kwargs"
            )

    cmd_handler = ctx.commands["learn"]["handler"]
    cmd_sig = inspect.signature(cmd_handler)
    for required_kw in ("source", "session_id", "session_key", "platform"):
        assert required_kw in cmd_sig.parameters


def test_end_to_end_hook_recorded_transcript_compat_with_learnharness_v1(tmp_path: Path) -> None:
    data_dir = tmp_path / "lh_data"
    ctx = FakeContext(config={"data_dir": str(data_dir)})
    plugin = LearnHarnessPlugin(ctx)
    plugin.register_all()

    sid = "sess_e2e_1"
    start_out = json.loads(
        ctx.tools["lh_start_session"]["handler"]({"input": "Gradient Descent"}, session_id=sid)
    )
    chat_id = start_out["chat_id"]

    # Turn 1: probe question
    plugin.hooks.pre_llm_call(
        session_id=sid, user_message="Teach me gradient descent.", turn_id="t1"
    )
    pq_out = ctx.tools["lh_probe_question"]["handler"](
        {"question": "What does the derivative tell you about a curve?"},
        session_id=sid,
    )
    plugin.hooks.post_tool_call(
        tool_name="lh_probe_question",
        args={"question": "What does the derivative tell you about a curve?"},
        result=pq_out,
        session_id=sid,
        turn_id="t1",
        tool_call_id="c1",
    )
    plugin.hooks.post_llm_call(
        session_id=sid,
        turn_id="t1",
        assistant_response="Before we start, what does a derivative tell you about a curve?",
    )

    # Turn 2: probe done + plan init
    plugin.hooks.pre_llm_call(
        session_id=sid, user_message="It gives the local slope.", turn_id="t2"
    )
    pd_out = ctx.tools["lh_probe_done"]["handler"](
        {"goal": "Understand gradient descent", "summary": "Knows derivatives as local slope."},
        session_id=sid,
    )
    pi_out = ctx.tools["lh_plan_init"]["handler"](
        {"mermaid": "graph TD\nlocal-slope[Local Slope] --> update-rule[Update Rule]"},
        session_id=sid,
    )
    plugin.hooks.post_tool_call(
        tool_name="lh_probe_done",
        args={
            "goal": "Understand gradient descent",
            "summary": "Knows derivatives as local slope.",
        },
        result=pd_out,
        session_id=sid,
        turn_id="t2",
        tool_call_id="c2",
    )
    plugin.hooks.post_tool_call(
        tool_name="lh_plan_init",
        args={"mermaid": "graph TD\nlocal-slope[Local Slope] --> update-rule[Update Rule]"},
        result=pi_out,
        session_id=sid,
        turn_id="t2",
        tool_call_id="c3",
    )
    plugin.hooks.post_llm_call(
        session_id=sid,
        turn_id="t2",
        assistant_response="Here is the minimal path: local slope to update rule. Confirm to begin.",
    )

    # Turn 3: teach question + complete
    plugin.hooks.pre_llm_call(session_id=sid, user_message="Confirmed.", turn_id="t3")
    tq_out = ctx.tools["lh_teach_question"]["handler"](
        {
            "node_id": "update-rule",
            "question_type": "check",
            "question": "Which direction relative to the gradient lowers loss?",
            "committed_answer": "Opposite the gradient.",
        },
        session_id=sid,
    )
    plugin.hooks.post_tool_call(
        tool_name="lh_teach_question",
        args={
            "node_id": "update-rule",
            "question_type": "check",
            "question": "Which direction relative to the gradient lowers loss?",
            "committed_answer": "Opposite the gradient.",
        },
        result=tq_out,
        session_id=sid,
        turn_id="t3",
        tool_call_id="c4",
    )
    plugin.hooks.post_llm_call(
        session_id=sid,
        turn_id="t3",
        assistant_response="To minimize loss locally, we step opposite the steepest ascent direction.",
    )

    plugin.hooks.pre_llm_call(session_id=sid, user_message="Opposite the gradient.", turn_id="t4")
    comp_out = ctx.tools["lh_complete_session"]["handler"](
        {"summary": "Mastered gradient descent step direction."},
        session_id=sid,
    )
    plugin.hooks.post_tool_call(
        tool_name="lh_complete_session",
        args={"summary": "Mastered gradient descent step direction."},
        result=comp_out,
        session_id=sid,
        turn_id="t4",
        tool_call_id="c5",
    )
    plugin.hooks.post_llm_call(
        session_id=sid,
        turn_id="t4",
        assistant_response="Correct. Session complete.",
    )

    sessions, graph_store, _ = plugin.get_stores()
    record = sessions.get_session(chat_id)
    assert record.tree is not None
    statuses = derive_plan_statuses(record.tree, record.messages)
    assert statuses.current == "update-rule"

    # Run deterministic GraphSteward extraction
    class _StaticLlm:
        def complete_structured(self, *, schema_name: str, **_kwargs: Any) -> StructuredCallResult:
            if schema_name == "session_findings":
                msg_id = next(
                    m["id"]
                    for m in record.messages
                    if m.get("role") == "assistant"
                    and any(
                        b.get("type") == "text" and "steepest ascent" in b.get("text", "")
                        for b in m.get("content", [])
                    )
                )
                return StructuredCallResult(
                    parsed={
                        "propositions": [
                            {
                                "id": "p1",
                                "name": "Gradient Descent Direction",
                                "statement": "Stepping opposite the gradient minimizes loss locally.",
                                "aliases": [],
                                "messageId": msg_id,
                            }
                        ],
                        "chains": [],
                    },
                    raw_text="",
                )
            return StructuredCallResult(parsed={"links": []}, raw_text="")

    steward = GraphSteward(sessions, graph_store, _StaticLlm())
    outcome = steward.extract_chat(chat_id)
    assert outcome.status == "extracted"
    assert outcome.nodes_added == 1

    # Verify LearnHarness's own sessions.py & graph.py scripts parse everything with 0 warnings
    sessions_py = LEARNHARNESS_SCRIPTS / "sessions.py"
    graph_py = LEARNHARNESS_SCRIPTS / "graph.py"
    if sessions_py.is_file() and graph_py.is_file():
        for cmd in (
            [
                sys.executable,
                str(sessions_py),
                "--data-dir",
                str(data_dir),
                "--format",
                "json",
                "list",
            ],
            [
                sys.executable,
                str(sessions_py),
                "--data-dir",
                str(data_dir),
                "--format",
                "json",
                "read",
                chat_id,
            ],
            [
                sys.executable,
                str(graph_py),
                "--data-dir",
                str(data_dir),
                "--format",
                "json",
                "sessions",
            ],
            [
                sys.executable,
                str(graph_py),
                "--data-dir",
                str(data_dir),
                "--format",
                "json",
                "propositions",
            ],
        ):
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            assert proc.returncode == 0, f"{cmd} failed: {proc.stderr}"
            assert proc.stderr == "", f"{cmd} emitted stderr warnings: {proc.stderr}"


def test_real_hermes_plugin_manager_when_available(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not HERMES_AGENT_ROOT.is_dir():
        pytest.skip("hermes-agent checkout not present")
    monkeypatch.syspath_prepend(str(HERMES_AGENT_ROOT))
    try:
        from hermes_cli.plugin_validate import validate_plugin_dir
    except ImportError as exc:
        pytest.skip(f"Hermes runtime dependencies not installed in plugin venv: {exc}")

    report = validate_plugin_dir(REPO_ROOT)
    assert report.ok, f"Hermes validate_plugin_dir failed: {report.failures}"
    assert not any("private core" in w.lower() for w in report.warnings)
