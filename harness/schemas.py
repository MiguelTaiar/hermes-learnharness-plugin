"""JSON Schemas for all 9 LearnHarness lh_* tools."""

from __future__ import annotations

from typing import Any

LH_START_SESSION_SCHEMA: dict[str, Any] = {
    "name": "lh_start_session",
    "description": (
        "Start a new LearnHarness structured teaching session from a topic, YouTube URL, "
        "or web article URL. Ingests the source, checks prior Knowledge Graph foundations, "
        "and enters the probe phase."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "input": {
                "type": "string",
                "description": "Learning topic, YouTube URL, or web article URL.",
            },
            "title": {
                "type": "string",
                "description": "Optional explicit lesson title.",
            },
        },
        "required": ["input"],
    },
}

LH_RESUME_SESSION_SCHEMA: dict[str, Any] = {
    "name": "lh_resume_session",
    "description": (
        "Resume a paused or prior LearnHarness lesson by chat_id (or the most recent lesson) "
        "at its exact saved phase, plan node, and pending question."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "chat_id": {
                "type": "string",
                "description": "Optional LearnHarness chat_id (defaults to last active lesson).",
            },
        },
        "required": [],
    },
}

LH_PAUSE_SESSION_SCHEMA: dict[str, Any] = {
    "name": "lh_pause_session",
    "description": (
        "Pause the active LearnHarness lesson and unbind it from this session so normal "
        "Hermes conversation resumes. Preserves exact phase and plan progress for later resume."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "reason": {
                "type": "string",
                "description": "Optional brief reason for pausing.",
            },
        },
        "required": [],
    },
}

LH_COMPLETE_SESSION_SCHEMA: dict[str, Any] = {
    "name": "lh_complete_session",
    "description": (
        "Complete the active LearnHarness lesson once the learner holds the goal inside a "
        "generative structure. Unbinds the session and triggers background Knowledge Graph extraction."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "summary": {
                "type": "string",
                "description": "Optional concise summary of what the learner mastered.",
            },
        },
        "required": [],
    },
}

LH_GRAPH_LOOKUP_SCHEMA: dict[str, Any] = {
    "name": "lh_graph_lookup",
    "description": (
        "Query the learner's proposition Knowledge Graph for prior foundations or summarize "
        "total propositions, reasoning chains, and covered sessions."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Optional search query; omit for a global Knowledge Graph overview.",
            },
            "limit": {
                "type": "integer",
                "description": "Maximum number of matching propositions to return (default 10).",
            },
        },
        "required": [],
    },
}

LH_PROBE_QUESTION_SCHEMA: dict[str, Any] = {
    "name": "lh_probe_question",
    "description": (
        "Record a single discriminating probe question in probe phase to bracket the learner's "
        "understanding before ending your turn. Only one probe question may be posed per turn."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": "Short, concrete question that distinguishes mental models.",
            },
            "target_strands": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional dependency strands this question tests.",
            },
            "why": {
                "type": "string",
                "description": "Optional note on what uncertainty this question resolves.",
            },
        },
        "required": ["question"],
    },
}

LH_PROBE_DONE_SCHEMA: dict[str, Any] = {
    "name": "lh_probe_done",
    "description": (
        "Conclude the probe phase once the learner's goal and edge of understanding are clear, "
        "transitioning the lesson to plan phase. Cannot be called on the same turn as lh_probe_question."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "goal": {
                "type": "string",
                "description": "Concrete target understanding for this lesson.",
            },
            "summary": {
                "type": "string",
                "description": "Evidence-based summary of what the learner holds and where reasoning stopped.",
            },
            "foundations_held": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional list of foundations the learner reliably reasons from.",
            },
            "gaps": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional list of gaps, misconceptions, or untested boundaries.",
            },
        },
        "required": ["goal", "summary"],
    },
}

LH_PLAN_INIT_SCHEMA: dict[str, Any] = {
    "name": "lh_plan_init",
    "description": (
        "Create or restructure the lesson's Mermaid `graph TD` dependency DAG. Node IDs must be "
        "lowercase slugs (a-z, 0-9, '-', '_'); `a --> b` means `a` must be understood before `b`."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "mermaid": {
                "type": "string",
                "description": "Mermaid `graph TD` definition with nodes and `-->` edges.",
            },
            "approach": {
                "type": "string",
                "description": "Optional brief summary of the planned teaching path.",
            },
        },
        "required": ["mermaid"],
    },
}

LH_TEACH_QUESTION_SCHEMA: dict[str, Any] = {
    "name": "lh_teach_question",
    "description": (
        "Record a single teaching question (`predict` before teaching a step, `check` after "
        "teaching prose is complete) targeting a plan node slug, pre-committing the expected "
        "answer and misconception signals before seeing the learner's reply."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "node_id": {
                "type": "string",
                "description": "Slug ID of the plan node this question targets.",
            },
            "question_type": {
                "type": "string",
                "enum": ["predict", "check"],
                "description": "'predict' before teaching the step; 'check' after teaching prose is done.",
            },
            "question": {
                "type": "string",
                "description": "The question posed to the learner.",
            },
            "committed_answer": {
                "type": "string",
                "description": "Pre-committed expected answer used to grade the learner's reply honestly.",
            },
            "misconception_signals": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional specific wrong-model signals to watch for.",
            },
        },
        "required": ["node_id", "question_type", "question", "committed_answer"],
    },
}

TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "lh_start_session": LH_START_SESSION_SCHEMA,
    "lh_resume_session": LH_RESUME_SESSION_SCHEMA,
    "lh_pause_session": LH_PAUSE_SESSION_SCHEMA,
    "lh_complete_session": LH_COMPLETE_SESSION_SCHEMA,
    "lh_graph_lookup": LH_GRAPH_LOOKUP_SCHEMA,
    "lh_probe_question": LH_PROBE_QUESTION_SCHEMA,
    "lh_probe_done": LH_PROBE_DONE_SCHEMA,
    "lh_plan_init": LH_PLAN_INIT_SCHEMA,
    "lh_teach_question": LH_TEACH_QUESTION_SCHEMA,
}
