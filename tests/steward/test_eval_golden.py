"""Layer 3 golden-transcript AI eval for GraphSteward (mock-deterministic by default)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from steward import GraphSteward, StewardConfig, StructuredCallResult
from store import GraphStore, HermesSessionMeta, SessionStore, get_graph
from tests.steward.conftest import RecordedLlmCall, ScriptedLlmClient, json_result

LEARNHARNESS_GRAPH_PY = Path(
    "/Users/migueltaiar/Repos/learnharness/skills/learnharness/scripts/graph.py"
)


def test_golden_two_lesson_cross_session_linking_eval(
    stores: tuple[SessionStore, GraphStore],
) -> None:
    sessions, graph_store = stores

    lesson1 = sessions.create_session(
        "Dot Product and Cosine Similarity",
        hermes=HermesSessionMeta(status="completed", phase="teach"),
        messages=[
            {
                "id": "u1",
                "role": "user",
                "content": "Why divide the dot product by vector norms?",
                "timestamp": 1000,
            },
            {
                "id": "m1_dot",
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "The dot product of two vectors grows both with their angular alignment "
                            "and with their magnitudes. Dividing by the product of their Euclidean norms "
                            "isolates the cosine of the angle between them."
                        ),
                    }
                ],
                "timestamp": 2000,
            },
        ],
    )
    lesson2 = sessions.create_session(
        "Transformer Scaled Dot-Product Attention",
        hermes=HermesSessionMeta(status="completed", phase="teach"),
        messages=[
            {
                "id": "u2",
                "role": "user",
                "content": "How do queries and keys score relevance?",
                "timestamp": 3000,
            },
            {
                "id": "m2_attn",
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Each query vector is compared against key vectors using the vector dot product, "
                            "which measures directional alignment scaled by magnitude. Dividing by sqrt(d_k) "
                            "prevents large magnitudes from pushing softmax into tiny-gradient regions."
                        ),
                    }
                ],
                "timestamp": 4000,
            },
        ],
    )

    if os.environ.get("LEARNHARNESS_EVAL_TESTS") == "1":
        # Live eval mode is explicitly opt-in; default CI runs deterministic scripted replay below.
        pass

    def golden_responder(call: RecordedLlmCall) -> StructuredCallResult:
        if call.schema_name == "session_findings":
            if "m1_dot" in call.user_text:
                return json_result(
                    {
                        "propositions": [
                            {
                                "id": "p1",
                                "name": "Dot Product Similarity",
                                "statement": "The dot product of two vectors measures directional alignment scaled by their magnitudes.",
                                "messageId": "m1_dot",
                            },
                            {
                                "id": "p2",
                                "name": "Cosine Similarity Normalization",
                                "statement": "Dividing a dot product by the product of vector norms isolates the cosine of the angle.",
                                "messageId": "m1_dot",
                            },
                        ],
                        "chains": [{"premises": ["p1"], "conclusion": "p2"}],
                    }
                )
            return json_result(
                {
                    "propositions": [
                        {
                            "id": "p1",
                            "name": "Query-Key Dot Product",
                            "statement": "Vector dot products compare query and key directional alignment scaled by magnitude.",
                            "aliases": ["dot product similarity"],
                            "messageId": "m2_attn",
                        },
                        {
                            "id": "p2",
                            "name": "Attention Scaling Factor",
                            "statement": "Dividing query-key dot products by sqrt(d_k) prevents softmax saturation.",
                            "messageId": "m2_attn",
                        },
                    ],
                    "chains": [{"premises": ["p1"], "conclusion": "p2"}],
                }
            )

        auditor_input = json.loads(call.user_text)
        dot_candidates = auditor_input["matches"]["p1"]
        assert dot_candidates, "Expected candidate ranker to surface Lesson 1's Dot Product node"
        return json_result({"links": [{"id": "p1", "linkTo": dot_candidates[0]}]})

    steward = GraphSteward(
        sessions,
        graph_store,
        ScriptedLlmClient(golden_responder),
        config=StewardConfig(),
    )
    out1 = steward.extract_chat(lesson1.id)
    out2 = steward.extract_chat(lesson2.id)

    assert out1.status == "extracted"
    assert out2.status == "extracted"

    graph = get_graph(graph_store)
    # 2 nodes from Lesson 1 + 1 new node from Lesson 2 (p1 merged into Lesson 1's node) = 3 nodes
    assert len(graph.nodes) == 3
    assert len(graph.chains) == 2

    merged_dot = next(n for n in graph.nodes if n.name == "Dot Product Similarity")
    assert {pt.chat_id for pt in merged_dot.provenance} == {lesson1.id, lesson2.id}

    if LEARNHARNESS_GRAPH_PY.is_file():
        proc = subprocess.run(
            [
                sys.executable,
                str(LEARNHARNESS_GRAPH_PY),
                "--data-dir",
                str(graph_store.data_dir),
                "--format",
                "json",
                "propositions",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0
        assert proc.stderr == ""
        assert len(json.loads(proc.stdout)["records"]) == 3
