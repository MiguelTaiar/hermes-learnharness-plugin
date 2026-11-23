# Layer 4 Human UAT Checklist (~5–10 min)

Automated Layers 1–3 already verify the state machine, SSRF defenses, concurrency locking, LearnHarness v1 compatibility, and multi-turn protocol invariants. This short checklist covers **only** the 3 human-only signals on live devices.

## Prerequisites (~1 min)

1. Plugin installed and enabled in your active Hermes profile (`hermes plugins enable learnharness`).
2. `hermes plugins doctor . --ci` and `hermes plugins validate .` exit `0`.
3. Telegram gateway and Hermes Desktop are connected to the same profile (or shared `data_dir`).

---

## 1. Real YouTube Ingestion Latency & Probing (Telegram, ~2 min)

- [ ] On **Telegram**, send `/learn https://www.youtube.com/watch?v=aircAruvnKk` (or any technical video with captions).
- [ ] Confirm perceived fetch + start latency feels acceptable and no raw stack trace or HTML noise appears.
- [ ] Confirm the agent asks **one** sharp probing question (no multi-paragraph lecture) before calling `lh_probe_done` and presenting a concise `graph TD` plan.

## 2. Subjective Teaching Quality & Zero Agreement Bias (~3 min)

- [ ] Confirm the plan and start Step 1.
- [ ] Deliberately give a **wrong answer** on a `check` question.
- [ ] Verify the reply uses a **dry register** (no `"Great question!"`, no `"Excellent!"`, no half-approval) and names the misconception plainly before repairing one step at a time.
- [ ] Complete one full step: did the explanation genuinely produce the **"click"**?

## 3. Cross-Channel Pause / Resume & Knowledge Graph (Telegram → Desktop, ~3 min)

- [ ] On **Telegram**, run `/learn pause`.
- [ ] Ask an unrelated normal question (e.g., `"What is 17 * 23?"`) and confirm normal Hermes behavior with zero LearnHarness interference.
- [ ] On **Hermes Desktop**, run `/learn resume`.
- [ ] Confirm it resumes at the exact `teach` node with **zero re-probing**.
- [ ] Finish with `/learn end`, wait a few seconds, and run `/learn graph` to confirm newly extracted propositions appear.

---

## Final Sign-Off

| Check | Result | Notes |
|---|---|---|
| Real YouTube/URL ingestion latency | [ ] Pass / [ ] Fail | |
| Teaching quality & "click" (dry voice, honest repair) | [ ] Pass / [ ] Fail | |
| Telegram ↔ Desktop `/learn pause` & `/learn resume` feel | [ ] Pass / [ ] Fail | |
