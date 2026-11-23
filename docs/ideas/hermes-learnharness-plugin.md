# Hermes LearnHarness Plugin

## Problem Statement
How might we bring LearnHarness's rigorous, gap-repairing teaching loop and proposition knowledge graph into a single cloud-hosted Hermes plugin—so a learner can drop any link or topic from any device, learn in natural voice or text, and build lasting understanding without ever leaving Hermes?

## Recommended Direction
**Rigorous Core, Background Graph:** Build an external Hermes plugin (`~/.hermes/plugins/learnharness/`) that pairs a bundled `SKILL.md` with structured Python tools (`probe`, `probe_done`, `plan_init`, `check_step`, `graph_read`) and lifecycle hooks (`pre_llm_call`, `pre_tool_call`, `post_tool_call`).

The plugin enforces LearnHarness's `probing → planning → teaching` state machine and turn-gating so the agent cannot skip diagnostic probing or lecture past an unanswered check. Learning sessions persist a portable **Lesson Checkpoint** (current Mermaid plan DAG, visited nodes, active misconceptions, and pending check) alongside a LearnHarness-aligned JSON/JSONL knowledge graph updated asynchronously in the background after sessions or milestones—leaving Hermes's native memory to handle general cross-topic continuity.

## Key Assumptions to Validate
- [ ] **Turn-gating in Hermes:** Hermes's plugin hooks/tools allow a `check_step` / `probe` question tool to cleanly end the agent's turn (or block follow-up output) until the user replies—verify in `~/Repos/hermes-agent`.
- [ ] **Cross-device checkpointing:** A plugin-managed session checkpoint can be resumed cleanly across Hermes channels (e.g., Telegram → Desktop/CLI) via `/learn resume`.
- [ ] **Inline link ingestion speed:** Fetching a YouTube transcript or web article synchronously at `/learn <url>` is fast enough for typical links without needing an async notification queue in v1.
- [ ] **Voice/text check-in ergonomics:** Natural voice/text replies ("think out loud") give enough reasoning signal without needing a separate multiple-choice/button UI in v1.

## MVP Scope
- **Explicit activation & controls:** `/learn <topic|url>` to start, `/learn resume` to continue across devices.
- **Content ingestion:** Synchronous YouTube transcript and web URL/article extraction at session start.
- **Hook-enforced teaching loop (#1):** `probing → planning (Mermaid DAG) → teaching` one reasoning step at a time, stepping back to repair missing foundations when a check reveals a gap.
- **Portable session state (#4):** Per-session checkpoint + transcript stored in plain JSON/JSONL.
- **Background knowledge graph (#5 & #6):** Post-session/milestone `Extract → Audit → Deterministic Merge` pipeline storing propositions and reasoning chains in a LearnHarness-compatible format, queried at the start of future probes.

## Not Doing (and Why)
- **One-handed / multiple-choice mode switcher (#2)** — Unnecessary complexity for v1; natural voice/text replies keep the interaction simpler and preserve richer reasoning signal.
- **Async "Drop-a-Link" push-notification queue (#3)** — Adds cross-channel routing and job-recovery complexity before the core teaching loop is proven; easy to add in v1.1.
- **Live mid-turn graph querying/extraction** — Adds latency and token cost to every turn; LearnHarness itself keeps extraction post-hoc.
- **Separate practice sessions** — Explicitly out of scope for v1.
- **Visual graph & Hermes Desktop UI widgets** — Deferred to v2; v1 lays down the compatible JSON/JSONL data layer so UI widgets can plug in later without migration.

## Open Questions
- How does `~/Repos/hermes-agent` handle plugin tool registration, `pre_tool_call` / `pre_llm_call` hooks, turn termination, and cross-channel session state?
- What is the cleanest way to handle YouTube transcripts in a cloud-hosted Hermes environment (e.g., `youtube-transcript-api` vs. fallback)?
