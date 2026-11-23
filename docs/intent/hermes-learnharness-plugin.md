# Intent: Hermes LearnHarness Plugin

*Confirmed: 2026-11-22*

## Statement of Intent

- **Outcome:** A shippable **Hermes plugin** (bundling a skill, structured tools, lifecycle hooks, and a file-based knowledge graph) that brings LearnHarness's structured teaching method into Hermes so you can send any YouTube video, URL, or topic and learn through it inside one agent.
- **User:** You first for everyday learning, packaged cleanly enough to ship so other Hermes users can install and use it too.
- **Why now:** You want both Hermes and LearnHarness in a single cloud-hostable solution—avoiding installing, switching between, or deploying two separate tools and avoiding needing your PC on 24/7.
- **Success:** You can start, switch, or finish learning sessions across any device (phone ↔ PC), and the agent consistently tells whether you actually understand a concept, steps back to build missing foundations one reasoning step at a time, and relies on a structured file-based knowledge graph (paired with Hermes's native memory for general continuity) across sessions.
- **Constraint:** Built as a standard external Hermes plugin (no forking Hermes core, no running the LearnHarness server/app), grounded in LearnHarness's actual mechanisms for probing/stepping back and structured graph storage so Hermes Desktop UI features can plug into it cleanly later.
- **Out of scope:** Separate practice sessions, visual/browsable knowledge-graph views, Hermes Desktop UI widgets (all deferred beyond v1), and running LearnHarness as a second service.

## Notes on Workspace & References

- **Target repository:** `/Users/migueltaiar/Repos/hermes-learnharness-plugin`
- **Reference codebase:** `/Users/migueltaiar/Repos/learnharness` (for studying LearnHarness's probing, planning, teaching, turn-gating, and knowledge-graph extraction mechanisms)
