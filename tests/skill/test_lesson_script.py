"""End-to-end checks for the portable guided-learning lesson script."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "skills" / "guided-learning" / "scripts" / "lesson.py"
PLAN = "graph TD\n  a[Raiz] --> b[Passo]\n  b --> c[Objetivo]\n"


@pytest.fixture
def run(tmp_path, monkeypatch):
    def _run(*args: str, stdin: str = "") -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(SCRIPT), *args],
            input=stdin, capture_output=True, text=True,
            env={"LEARN_HOME": str(tmp_path), "PATH": "/usr/bin:/bin"},
        )
    return _run


def test_full_lesson_enforces_order(run):
    assert run("start", "tema").returncode == 0
    assert run("plan", stdin=PLAN).returncode == 2  # still probing
    assert run("ask", "--type", "probe", "--question", "q1").returncode == 0
    assert run("ask", "--type", "probe", "--question", "q2").returncode == 2  # one per turn
    assert run("grade", "--verdict", "correct", "--reply", "r").returncode == 0
    assert run("probe-done", "--goal", "g", "--summary", "s").returncode == 0
    assert run("plan", stdin=PLAN).returncode == 0
    ask_c = ("ask", "--type", "check", "--node", "a", "--question", "q", "--answer", "x")
    assert run(*ask_c).returncode == 2  # plan not confirmed
    assert run("confirm").returncode == 0
    assert run("ask", "--type", "check", "--node", "a", "--question", "q").returncode == 2  # no pre-commit
    assert run("ask", "--type", "check", "--node", "zz", "--question", "q", "--answer", "x").returncode == 2
    assert run(*ask_c).returncode == 0
    assert run("complete", "--summary", "s").returncode == 2  # question pending
    out = run("grade", "--verdict", "correct", "--reply", "x")
    assert "Ready nodes: b" in out.stdout
    status = run("status").stdout
    assert "[understood] a" in status and "phase=teach" in status
    assert run("complete", "--summary", "s").returncode == 0


def test_rejects_cyclic_and_bad_slug_plans(run):
    run("start", "t")
    run("probe-done", "--goal", "g", "--summary", "s")
    assert run("plan", stdin="graph TD\n a --> b\n b --> a\n").returncode == 2
    assert run("plan", stdin="graph TD\n Bad_Id --> b\n").returncode == 2


def test_pause_resume_and_graph(run):
    run("start", "t")
    assert run("pause").returncode == 0
    assert run("ask", "--type", "probe", "--question", "q").returncode == 2
    assert "phase=probe" in run("resume").stdout
    n1 = run("graph-add-node", "--name", "A", "--statement", "A é verdade.").stdout.strip()
    n2 = run("graph-add-node", "--name", "B", "--statement", "B segue de A.").stdout.strip()
    assert run("graph-add-node", "--name", "A", "--statement", "a é verdade.").stdout.startswith("Already")
    assert run("graph-add-chain", "--premises", n1, "--conclusion", n2).returncode == 0
    assert run("graph-add-chain", "--premises", "n_x", "--conclusion", n2).returncode == 2
    assert n1 in run("graph", "verdade").stdout
