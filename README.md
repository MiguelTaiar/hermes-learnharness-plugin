# LearnHarness for Hermes Agent

Structured teaching engine (`probe -> Mermaid DAG plan -> one reasoning step at a time`) and proposition Knowledge Graph plugin for [Hermes Agent](https://github.com/NousResearch/hermes-agent), across CLI, Hermes Desktop, Telegram, Discord, and Slack.

## What It Does

- **Hook-enforced rigor (`probe -> plan -> teach`):** `pre_tool_call` and `pre_llm_call` turn LearnHarness's pedagogy into a state machine inside Hermes—refusing to plan before probing finishes, refusing to teach before the learner confirms the Mermaid `graph TD` plan, and limiting teaching to one `predict`/`check` reasoning step per turn.
- **Pre-committed grading & zero agreement bias:** Before seeing the learner's reply, `lh_teach_question` commits `committed_answer` and `misconception_signals`, then injects them into the next turn so wrong answers are named plainly and repaired step-by-step.
- **Cross-channel pause & resume:** Start a lesson from a YouTube link on Telegram (`/learn <url>`), pause anytime (`/learn pause`) to use normal Hermes with zero overhead, and resume at the exact saved node on Hermes Desktop (`/learn resume`).
- **Silent Knowledge Graph (`graph-steward`):** Runs `Extract -> Audit -> Merge` asynchronously after `/learn end`, session finalize/reset, or idle sweeps—writing native LearnHarness v1 `chats/*.json` and `graph/*.jsonl` files.

## Installation & Enabling

### Install from Git / Catalog

```bash
hermes plugins install <repo-url>
hermes plugins enable learnharness
```

### Local Development Install

```bash
ln -s /path/to/hermes-learnharness-plugin ~/.hermes/plugins/learnharness
hermes plugins enable learnharness
```

Runtime Python dependencies (`youtube-transcript-api>=1.0,<2`, `httpx>=0.27,<1`) are declared in `pyproject.toml`.

## Configuration

Configure via `hermes plugins config learnharness`, Hermes Desktop (**Settings → Plugins → learnharness**), or `~/.hermes/config.yaml`:

| Setting | Type | Default | Description |
|---|---|---|---|
| `data_dir` | `str` | `""` | Custom directory for `chats/` and `graph/` (defaults to `$HERMES_HOME/plugin-data/learnharness`) |
| `graph_extraction_enabled` | `bool` | `true` | Silently extract propositions and reasoning chains after sessions end |
| `preferred_languages` | `list` | `["en"]` | Preferred language codes for YouTube captions |
| `max_inline_chars` | `int` | `8000` | Maximum characters of ingested source text kept in session context |
| `chunk_token_budget` | `int` | `4096` | Token budget per background Knowledge Graph extraction batch |

### Optional Auxiliary Model Routing & Gateway Auto-Kickoff

```yaml
plugins:
  entries:
    learnharness:
      settings:
        data_dir: ""
        graph_extraction_enabled: true
        # Optional: allow /learn <topic> on Telegram/Discord/Slack to auto-start the first LLM turn
        allow_gateway_injection: true

# Optional: route background Knowledge Graph extraction to a dedicated fast/cheap model
auxiliary:
  learnharness_graph_steward:
    provider: openai
    model: gpt-4o-mini
```

If `allow_gateway_injection` is disabled (Hermes default), `/learn <topic>` returns a ready card and starts probing on your next reply.

## `/learn` Slash Commands

| Command | Behavior |
|---|---|
| `/learn <topic \| youtube-url \| article-url>` | Ingests the source, checks prior Knowledge Graph foundations, and begins probing |
| `/learn resume [chat-id]` | Resumes your most recent (or specified) lesson at its exact phase, plan node, and pending question |
| `/learn status` | Shows active lesson phase, Mermaid plan progress, source status, and Knowledge Graph counts |
| `/learn pause` | Pauses the active lesson and restores normal Hermes chat |
| `/learn end` | Marks the active lesson completed and triggers background Knowledge Graph extraction |
| `/learn list` | Lists recent LearnHarness lessons (`chat_id`, title, status, phase, updated timestamp) |
| `/learn graph [query]` | Summarizes the Knowledge Graph or searches matching propositions |
| `/learn help` | Prints command usage |

## Architecture & Data Format

```text
hermes-learnharness-plugin/
├── plugin.yaml                 # Hermes v2 manifest (9 tools, 7 hooks, 5 config_schema keys)
├── __init__.py                 # register(ctx) entry point
├── skills/learnharness/SKILL.md
├── store/                      # Stdlib-only LearnHarness v1 chats/*.json & graph/*.jsonl + file locking
├── ingestion/                  # Topic / YouTube / SSRF-safe web article ingestion
├── steward/                    # Background Extract -> Audit -> Merge Knowledge Graph pipeline
└── harness/                    # Phase state machine, 9 lh_* tools, 7 hooks, /learn router
```

All persisted files follow LearnHarness v1 format (`chats/chat_<hex>.json`, `graph/format.json`, `nodes.jsonl`, `chains.jsonl`, `coverage.jsonl`, `sessions.jsonl`) and are readable directly by LearnHarness's `sessions.py` and `graph.py` scripts.

## Verification & Troubleshooting

```bash
# Run offline unit, concurrency, SSRF, host conformance, and simulated-learner tests
uv run pytest tests/store tests/ingestion tests/steward tests/harness tests/evals -v

# Opt-in live network & live LLM-as-judge evals
LEARNHARNESS_LIVE_TESTS=1 uv run pytest tests/ingestion/test_live_smoke.py -v
LEARNHARNESS_EVAL_TESTS=1 OPENAI_API_KEY=... uv run pytest tests/evals/test_simulated_learner.py -v

# Hermes plugin diagnostics (run in your Hermes environment)
hermes plugins doctor . --ci
hermes plugins validate .
hermes logs --level WARNING | grep -i plugin
```

For final live Telegram ↔ Desktop verification, see [`docs/uat-checklist.md`](docs/uat-checklist.md).
