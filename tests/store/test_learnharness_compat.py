"""LearnHarness v1 cross-compatibility and stdlib-only purity tests."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

from store import (
    AuditVerdicts,
    CoverageEntry,
    ExtractedChain,
    ExtractedProposition,
    GraphStore,
    HermesSessionMeta,
    SessionFindings,
    SessionStore,
    SourceRef,
    coverage_of,
    merge_findings,
    parse_and_create_tree,
)

LEARNHARNESS_SCRIPTS = Path("/Users/migueltaiar/Repos/learnharness/skills/learnharness/scripts")


def test_store_package_uses_stdlib_only() -> None:
    store_dir = Path(__file__).resolve().parents[2] / "store"
    allowed_local = {p.stem for p in store_dir.glob("*.py")}
    for py_file in store_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top in sys.stdlib_module_names, (
                        f"{py_file.name} imports non-stdlib {top}"
                    )
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    continue
                if node.module:
                    top = node.module.split(".")[0]
                    # store.paths lazily imports optional Hermes plugin_storage inside a try/except
                    if py_file.name == "paths.py" and top == "plugins":
                        continue
                    assert top in sys.stdlib_module_names or top in allowed_local, (
                        f"{py_file.name} imports non-stdlib {top}"
                    )


def test_learnharness_v1_schema_and_reader_scripts_compat(data_dir: Path) -> None:
    sessions = SessionStore(data_dir)
    graph_store = GraphStore(data_dir)

    tree = parse_and_create_tree(
        "graph TD\nkeys_queries[Keys and Queries] --> attention_weights[Attention Weights]"
    )
    c1 = sessions.create_session(
        "Self-Attention Mechanics",
        tree=tree,
        hermes=HermesSessionMeta(
            status="completed",
            phase="teach",
            source=SourceRef(
                kind="topic",
                ref="Self-Attention Mechanics",
                title="Self-Attention Mechanics",
                ingested_at="2026-11-22T10:00:00Z",
            ),
        ),
        messages=[
            {
                "id": "msg_u1",
                "role": "user",
                "content": "How does self-attention work?",
                "timestamp": 1763829000000,
            },
            {
                "id": "msg_a1",
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": "Each token projects to a query, key, and value vector.",
                    },
                    {
                        "type": "toolCall",
                        "id": "call_1",
                        "name": "lh_check",
                        "arguments": {"nodeId": "keys_queries"},
                    },
                ],
                "timestamp": 1763829005000,
            },
        ],
        now_iso="2026-11-22T10:00:00Z",
    )

    cov1 = coverage_of(c1.messages, graph_store.read_coverage(), c1.id)
    entries1 = [
        CoverageEntry(
            c1.id,
            cov1.slots[i].message_id,
            cov1.slots[i].fp,
            cov1.slots[i].tokens,
            "2026-11-22T10:05:00Z",
        )
        for i in cov1.uncovered
    ]
    merge_findings(
        c1.id,
        SessionFindings(
            propositions=(
                ExtractedProposition(
                    "p1",
                    "QKV Projection",
                    "Tokens project to query, key, and value vectors.",
                    message_id="msg_a1",
                ),
                ExtractedProposition(
                    "p2",
                    "Attention Weights",
                    "Dot products of queries and keys yield attention weights.",
                    message_id="msg_a1",
                ),
            ),
            chains=(ExtractedChain(("p1",), "p2"),),
        ),
        AuditVerdicts(links=()),
        graph_store,
        folded_at="2026-11-22T10:05:00Z",
        coverage=entries1,
        now_iso="2026-11-22T10:05:00Z",
    )

    # Built-in v1 contract assertions (always run, even in standalone CI)
    chat_json = json.loads((data_dir / "chats" / f"{c1.id}.json").read_text(encoding="utf-8"))
    assert chat_json["version"] == 1
    assert chat_json["id"] == c1.id
    assert isinstance(chat_json["messages"], list)
    assert json.loads((data_dir / "graph" / "format.json").read_text(encoding="utf-8")) == {
        "version": 1
    }

    # If LearnHarness repo is present locally, verify its real read-only scripts parse our output cleanly
    sessions_py = LEARNHARNESS_SCRIPTS / "sessions.py"
    graph_py = LEARNHARNESS_SCRIPTS / "graph.py"
    if not (sessions_py.is_file() and graph_py.is_file()):
        return

    for cmd in (
        [sys.executable, str(sessions_py), "--data-dir", str(data_dir), "--format", "json", "list"],
        [
            sys.executable,
            str(sessions_py),
            "--data-dir",
            str(data_dir),
            "--format",
            "json",
            "read",
            c1.id,
        ],
        [
            sys.executable,
            str(sessions_py),
            "--data-dir",
            str(data_dir),
            "--format",
            "markdown",
            "read",
            c1.id,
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
        [
            sys.executable,
            str(graph_py),
            "--data-dir",
            str(data_dir),
            "--format",
            "json",
            "find",
            "QKV",
        ],
        [sys.executable, str(graph_py), "--data-dir", str(data_dir), "--format", "json", "chains"],
    ):
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"{cmd} failed: {proc.stderr}"
        assert proc.stderr == "", f"{cmd} emitted stderr warnings: {proc.stderr}"

    props_out = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                str(graph_py),
                "--data-dir",
                str(data_dir),
                "--format",
                "json",
                "propositions",
            ],
            text=True,
        )
    )
    assert len(props_out["records"]) == 2
    chains_out = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                str(graph_py),
                "--data-dir",
                str(data_dir),
                "--format",
                "json",
                "chains",
            ],
            text=True,
        )
    )
    assert len(chains_out["records"]) == 1
