#!/usr/bin/env python3
"""Portable lesson state manager for the guided-learning skill (stdlib only).

Plays the role the Hermes hooks play in the LearnHarness plugin: it stores the
lesson checkpoint and REFUSES out-of-order moves (plan before probe is done,
teaching before the plan is confirmed, two questions in one turn, grading
without a pre-committed answer).

State lives in $LEARN_HOME (default ~/.learning):
  lessons/<id>.json     one checkpoint per lesson
  graph/nodes.jsonl     propositions (true, standalone ideas)
  graph/chains.jsonl    premises -> conclusion derivations
  current               id of the active lesson

Exit code 2 = move refused (read the message, fix the move, do not force it).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import sys
from datetime import datetime, timezone
from pathlib import Path

HOME = Path(os.environ.get("LEARN_HOME") or Path.home() / ".learning")
LESSONS = HOME / "lessons"
GRAPH = HOME / "graph"
CURRENT = HOME / "current"

SLUG_RE = re.compile(r"^[a-z0-9]+([_-][a-z0-9]+)*$")
HEADER_RE = re.compile(r"^(graph|flowchart)\s+(td|tb)\s*$", re.IGNORECASE)
NODE_RE = re.compile(r'^([^\s()\[\]]+)\s*(?:\[([^\[\]]*)\]|\(([^()]*)\))?$')

DIRECTIVES = {
    "probe": (
        "PROBE: measure what the learner already holds; make the goal concrete.\n"
        "- One short discriminating question per turn (binary-search floor and ceiling).\n"
        "- Do not teach. Skip strands the graph already shows as solid.\n"
        "- Enough evidence -> `probe-done` (no question pending), one closing sentence."
    ),
    "plan": (
        "PLAN: minimal Mermaid `graph TD` DAG of what must be understood, roots = unconditional truths.\n"
        "- `a --> b` means a is required before b. Lowercase slug ids.\n"
        "- Explain the approach in brief prose. Presenting the plan ends the turn.\n"
        "- Teach only after the learner confirms (`confirm`)."
    ),
    "teach": (
        "TEACH: one reasoning step per turn. Unconditional truths first; motivated discovery\n"
        "('how could I have discovered this?').\n"
        "- `predict` before a step, `check` after its prose. Nothing after the question.\n"
        "- On a miss: name the misconception plainly, repair one step; re-plan if a foundation is missing.\n"
        "- Goal sits inside a generative structure -> `complete`, then extract to the graph."
    ),
}
VOICE = (
    "Voice: dry. No praise, no performed excitement, no half-approval of wrong answers. "
    "Name errors plainly. No padding, no hedging."
)


class Refused(Exception):
    pass


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def save(state: dict) -> None:
    LESSONS.mkdir(parents=True, exist_ok=True)
    state["updated"] = now()
    path = LESSONS / f"{state['id']}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def load(lesson_id: str | None = None) -> dict:
    if lesson_id is None:
        if not CURRENT.exists():
            raise Refused("No active lesson. Run `start <topic>` or `resume <id>`.")
        lesson_id = CURRENT.read_text(encoding="utf-8").strip()
    path = LESSONS / f"{lesson_id}.json"
    if not path.exists():
        raise Refused(f"Lesson '{lesson_id}' not found. Run `list`.")
    return json.loads(path.read_text(encoding="utf-8"))


def active() -> dict:
    state = load()
    if state["status"] != "active":
        raise Refused(f"Lesson {state['id']} is {state['status']}. Run `resume {state['id']}`.")
    return state


def log(state: dict, kind: str, **data) -> None:
    state["log"].append({"at": now(), "kind": kind, **data})


# ---------------------------------------------------------------- plan parsing
def parse_plan(text: str) -> tuple[list[dict], list[tuple[str, str]]]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("%%")]
    problems: list[str] = []
    if not lines or not HEADER_RE.match(lines[0]):
        raise Refused("Plan must start with `graph TD`.")
    nodes: dict[str, str] = {}
    edges: list[tuple[str, str]] = []

    def node(token: str, n: int) -> str | None:
        m = NODE_RE.match(token.strip())
        if not m:
            problems.append(f"line {n}: cannot read node `{token.strip()}`")
            return None
        nid, label = m.group(1), (m.group(2) or m.group(3) or "").strip().strip("\"'")
        if not SLUG_RE.match(nid):
            problems.append(f"line {n}: id `{nid}` must be a lowercase slug (a-z, 0-9, -, _)")
            return None
        if label or nid not in nodes:
            nodes[nid] = label or nodes.get(nid) or nid
        return nid

    for n, ln in enumerate(lines[1:], start=2):
        parts = re.split(r"-->", ln)
        ids = [node(p, n) for p in parts]
        for a, b in zip(ids, ids[1:]):
            if a and b:
                edges.append((a, b))
    if problems:
        raise Refused("Plan rejected:\n" + "\n".join(problems))
    if not nodes:
        raise Refused("Plan has no nodes.")
    # cycle check (Kahn)
    indeg = {k: 0 for k in nodes}
    for _, b in edges:
        indeg[b] += 1
    queue = [k for k, v in indeg.items() if v == 0]
    seen = 0
    while queue:
        k = queue.pop()
        seen += 1
        for a, b in edges:
            if a == k:
                indeg[b] -= 1
                if indeg[b] == 0:
                    queue.append(b)
    if seen != len(nodes):
        raise Refused("Plan has a cycle; a dependency plan must be a DAG.")
    return [{"id": k, "title": v} for k, v in nodes.items()], edges


def node_status(state: dict) -> dict[str, str]:
    plan = state.get("plan") or {}
    understood = set(state.get("understood", []))
    current = (state.get("pending") or {}).get("node") or state.get("last_node")
    out = {}
    for nd in plan.get("nodes", []):
        nid = nd["id"]
        out[nid] = "understood" if nid in understood else "current" if nid == current else "upcoming"
    return out


def ready_nodes(state: dict) -> list[str]:
    """Upcoming nodes whose prerequisites are all understood."""
    plan = state.get("plan") or {}
    understood = set(state.get("understood", []))
    reqs: dict[str, set[str]] = {nd["id"]: set() for nd in plan.get("nodes", [])}
    for a, b in plan.get("edges", []):
        reqs[b].add(a)
    return [n for n, r in reqs.items() if n not in understood and r <= understood]


# ---------------------------------------------------------------- graph
def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def graph_search(query: str, limit: int = 10) -> list[dict]:
    words = [w for w in re.findall(r"\w+", query.lower()) if len(w) > 2]
    scored = []
    for nd in read_jsonl(GRAPH / "nodes.jsonl"):
        hay = f"{nd['name']} {nd['statement']}".lower()
        score = sum(hay.count(w) for w in words) if words else 1
        if score:
            scored.append((score, nd))
    scored.sort(key=lambda t: -t[0])
    return [nd for _, nd in scored[:limit]]


# ---------------------------------------------------------------- commands
def cmd_start(a) -> str:
    lid = "l_" + secrets.token_hex(4)
    state = {
        "id": lid, "topic": a.topic, "source": a.source or "", "status": "active",
        "phase": "probe", "gate": None, "pending": None, "goal": "", "probe_summary": "",
        "held": [], "gaps": [], "plan": None, "plan_version": 0, "understood": [],
        "last_node": None, "misses": [], "summary": "", "created": now(), "log": [],
    }
    log(state, "start", topic=a.topic)
    save(state)
    HOME.mkdir(parents=True, exist_ok=True)
    CURRENT.write_text(lid, encoding="utf-8")
    hits = graph_search(a.topic, 8)
    out = [f"Started {lid} (phase: probe)."]
    if hits:
        out.append("Graph foundations already held (do not re-probe):")
        out += [f"- {h['id']} | {h['name']}: {h['statement']}" for h in hits]
    return "\n".join(out)


def cmd_ask(a) -> str:
    s = active()
    if s["gate"]:
        raise Refused(f"A question is already pending ({s['gate']}). End the turn and wait for the reply.")
    if a.type == "probe":
        if s["phase"] != "probe":
            raise Refused(f"Probe questions are only for the probe phase (now: {s['phase']}).")
        s["pending"] = {"type": "probe", "question": a.question, "tests": a.tests or ""}
        s["gate"] = "awaiting_probe_answer"
    else:
        if s["phase"] == "probe":
            raise Refused("Finish probing (`probe-done`) and get a plan confirmed first.")
        if not s["plan"]:
            raise Refused("No plan. Write one with `plan`.")
        if not s.get("plan_confirmed"):
            raise Refused("The learner has not confirmed the plan. Present it and wait; then `confirm`.")
        ids = [n["id"] for n in s["plan"]["nodes"]]
        if a.node not in ids:
            raise Refused(f"Unknown node '{a.node}'. Valid: {', '.join(ids)}. Re-plan if needed.")
        if not a.answer:
            raise Refused("Pre-commit the expected answer (--answer) before asking.")
        s["pending"] = {"type": a.type, "node": a.node, "question": a.question,
                        "answer": a.answer, "signals": a.signals or []}
        s["gate"] = "awaiting_teach_answer"
        s["phase"] = "teach"
        s["last_node"] = a.node
    log(s, "ask", **s["pending"])
    save(s)
    return "Question recorded. Put it last in your message and END THE TURN."


def cmd_grade(a) -> str:
    s = active()
    p = s["pending"]
    if not p:
        raise Refused("No pending question to grade.")
    entry = {"question": p["question"], "reply": a.reply, "verdict": a.verdict, "note": a.note or ""}
    if p["type"] != "probe":
        entry |= {"node": p["node"], "type": p["type"], "committed": p["answer"]}
        if a.verdict == "wrong" or a.verdict == "partial":
            s["misses"].append({"node": p["node"], "misconception": a.note or "", "at": now()})
        if p["type"] == "check" and a.verdict == "correct" and p["node"] not in s["understood"]:
            s["understood"].append(p["node"])
    log(s, "grade", **entry)
    s["pending"], s["gate"] = None, None
    save(s)
    msg = [f"Graded: {a.verdict}."]
    if p["type"] != "probe":
        if a.verdict != "correct":
            msg.append("Name the error plainly, repair one step. Missing foundation? -> `plan` (re-plan).")
        nxt = ready_nodes(s)
        msg.append("Ready nodes: " + (", ".join(nxt) if nxt else "none -> consider `complete`."))
    return "\n".join(msg)


def cmd_probe_done(a) -> str:
    s = active()
    if s["phase"] != "probe":
        raise Refused(f"Not in probe (now: {s['phase']}).")
    if s["gate"]:
        raise Refused("A probe question is pending. Wait for the reply and `grade` it first.")
    s |= {"phase": "plan", "goal": a.goal, "probe_summary": a.summary,
          "held": a.held or [], "gaps": a.gaps or []}
    log(s, "probe_done", goal=a.goal, summary=a.summary)
    save(s)
    return "Phase: plan. Write the Mermaid DAG next (can be this same turn or the next)."


def cmd_plan(a) -> str:
    s = active()
    if s["phase"] == "probe":
        raise Refused("Finish probing with `probe-done` before planning.")
    if s["gate"] == "awaiting_teach_answer":
        raise Refused("A teaching question is pending. Grade the reply first.")
    text = Path(a.file).read_text(encoding="utf-8") if a.file else sys.stdin.read()
    nodes, edges = parse_plan(text)
    s["plan_version"] += 1
    s["plan"] = {"version": s["plan_version"], "mermaid": text.strip(), "approach": a.approach or "",
                 "nodes": nodes, "edges": edges}
    s["understood"] = [n for n in s["understood"] if n in {x["id"] for x in nodes}]
    s["plan_confirmed"] = False
    s["gate"] = "awaiting_plan_confirmation"
    log(s, "plan", version=s["plan_version"], nodes=[n["id"] for n in nodes])
    save(s)
    return (f"Plan v{s['plan_version']} accepted ({len(nodes)} nodes). Show the diagram, explain briefly, "
            "END THE TURN and wait for confirmation.")


def cmd_confirm(a) -> str:
    s = active()
    if s["gate"] != "awaiting_plan_confirmation":
        raise Refused("No plan is awaiting confirmation.")
    s["plan_confirmed"], s["gate"] = True, None
    log(s, "confirm")
    save(s)
    return "Plan confirmed. Start at a ready node: " + ", ".join(ready_nodes(s))


def cmd_status(a) -> str:
    s = load(a.id)
    lines = [f"<lesson_state id={s['id']} status={s['status']} phase={s['phase']} gate={s['gate']}>",
             f"Topic: {s['topic']}" + (f" | Source: {s['source']}" if s["source"] else ""),
             DIRECTIVES[s["phase"]], VOICE]
    if s["goal"]:
        lines.append(f"Goal: {s['goal']}\nProbe summary: {s['probe_summary']}")
    if s["plan"]:
        st = node_status(s)
        lines.append(f"Plan v{s['plan']['version']} (confirmed={s.get('plan_confirmed')}):")
        lines += [f"- [{st[n['id']]}] {n['id']}: {n['title']}" for n in s["plan"]["nodes"]]
        lines.append("Edges: " + ", ".join(f"{x}->{y}" for x, y in s["plan"]["edges"]))
        lines.append("Ready: " + ", ".join(ready_nodes(s)))
    if s["misses"]:
        lines.append("Recent misses: " + "; ".join(f"{m['node']}: {m['misconception']}" for m in s["misses"][-3:]))
    p = s["pending"]
    if p:
        lines.append(f"PENDING {p['type']}: {p['question']}")
        if p.get("answer"):
            lines.append(f"Pre-committed answer: {p['answer']}")
            if p.get("signals"):
                lines.append("Misconception signals: " + "; ".join(p["signals"]))
            lines.append("Grade the learner's reply against the pre-committed answer, with zero agreement bias.")
    lines.append("</lesson_state>")
    return "\n".join(lines)[:6500]


def cmd_pause(a) -> str:
    s = active()
    s["status"] = "paused"
    log(s, "pause")
    save(s)
    return f"Paused {s['id']}. Resume with `resume {s['id']}`."


def cmd_resume(a) -> str:
    s = load(a.id) if a.id else (load() if CURRENT.exists() else None)
    if s is None:
        rows = sorted(LESSONS.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True) if LESSONS.exists() else []
        if not rows:
            raise Refused("No lessons to resume.")
        s = json.loads(rows[0].read_text(encoding="utf-8"))
    if s["status"] == "completed":
        raise Refused(f"Lesson {s['id']} is completed.")
    s["status"] = "active"
    log(s, "resume")
    save(s)
    CURRENT.write_text(s["id"], encoding="utf-8")
    a.id = s["id"]
    return cmd_status(a)


def cmd_complete(a) -> str:
    s = active()
    if s["phase"] != "teach":
        raise Refused("A lesson can only be completed in the teach phase.")
    if s["gate"]:
        raise Refused("A question is pending. Grade it first.")
    s["status"], s["summary"] = "completed", a.summary
    log(s, "complete", summary=a.summary)
    save(s)
    return ("Completed. Now extract to the graph: `graph-add-node` for each load-bearing TRUE idea taught "
            "(misconceptions enter as their correction), then `graph-add-chain` for each derivation.")


def cmd_list(a) -> str:
    rows = sorted(LESSONS.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True) if LESSONS.exists() else []
    out = []
    for p in rows[:20]:
        s = json.loads(p.read_text(encoding="utf-8"))
        out.append(f"{s['id']}  {s['status']:<9} {s['phase']:<5} {s['updated']}  {s['topic']}")
    return "\n".join(out) or "No lessons."


def cmd_graph_add_node(a) -> str:
    existing = read_jsonl(GRAPH / "nodes.jsonl")
    for nd in existing:
        if nd["statement"].strip().lower() == a.statement.strip().lower():
            return f"Already present as {nd['id']}."
    nid = "n_" + secrets.token_hex(4)
    lesson = CURRENT.read_text(encoding="utf-8").strip() if CURRENT.exists() else ""
    append_jsonl(GRAPH / "nodes.jsonl", {"id": nid, "name": a.name, "statement": a.statement,
                                         "lesson": lesson, "created": now()})
    return nid


def cmd_graph_add_chain(a) -> str:
    ids = {nd["id"] for nd in read_jsonl(GRAPH / "nodes.jsonl")}
    missing = [x for x in [*a.premises, a.conclusion] if x not in ids]
    if missing:
        raise Refused(f"Unknown node ids: {', '.join(missing)}. Add the nodes first.")
    if a.conclusion in a.premises:
        raise Refused("A conclusion cannot be its own premise.")
    append_jsonl(GRAPH / "chains.jsonl", {"premises": a.premises, "conclusion": a.conclusion, "created": now()})
    return "Chain recorded."


def cmd_graph(a) -> str:
    if a.query:
        hits = graph_search(a.query, a.limit)
        return "\n".join(f"{h['id']} | {h['name']}: {h['statement']}" for h in hits) or "No matches."
    nodes, chains = read_jsonl(GRAPH / "nodes.jsonl"), read_jsonl(GRAPH / "chains.jsonl")
    return f"{len(nodes)} propositions, {len(chains)} chains in {GRAPH}."


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="lesson.py", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("start"); p.add_argument("topic"); p.add_argument("--source"); p.set_defaults(f=cmd_start)
    p = sub.add_parser("ask"); p.add_argument("--type", choices=["probe", "predict", "check"], required=True)
    p.add_argument("--question", required=True); p.add_argument("--node"); p.add_argument("--answer")
    p.add_argument("--signals", nargs="*"); p.add_argument("--tests"); p.set_defaults(f=cmd_ask)
    p = sub.add_parser("grade"); p.add_argument("--verdict", choices=["correct", "partial", "wrong"], required=True)
    p.add_argument("--reply", required=True); p.add_argument("--note"); p.set_defaults(f=cmd_grade)
    p = sub.add_parser("probe-done"); p.add_argument("--goal", required=True); p.add_argument("--summary", required=True)
    p.add_argument("--held", nargs="*"); p.add_argument("--gaps", nargs="*"); p.set_defaults(f=cmd_probe_done)
    p = sub.add_parser("plan"); p.add_argument("--file"); p.add_argument("--approach"); p.set_defaults(f=cmd_plan)
    sub.add_parser("confirm").set_defaults(f=cmd_confirm)
    p = sub.add_parser("status"); p.add_argument("id", nargs="?"); p.set_defaults(f=cmd_status)
    sub.add_parser("pause").set_defaults(f=cmd_pause)
    p = sub.add_parser("resume"); p.add_argument("id", nargs="?"); p.set_defaults(f=cmd_resume)
    p = sub.add_parser("complete"); p.add_argument("--summary", required=True); p.set_defaults(f=cmd_complete)
    sub.add_parser("list").set_defaults(f=cmd_list)
    p = sub.add_parser("graph-add-node"); p.add_argument("--name", required=True); p.add_argument("--statement", required=True)
    p.set_defaults(f=cmd_graph_add_node)
    p = sub.add_parser("graph-add-chain"); p.add_argument("--premises", nargs="+", required=True)
    p.add_argument("--conclusion", required=True); p.set_defaults(f=cmd_graph_add_chain)
    p = sub.add_parser("graph"); p.add_argument("query", nargs="?"); p.add_argument("--limit", type=int, default=10)
    p.set_defaults(f=cmd_graph)
    a = ap.parse_args(argv)
    try:
        print(a.f(a))
        return 0
    except Refused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
