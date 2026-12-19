# Epistemic Debugging Engine

The engine implements the workflow from the research plan:

`experiment information → anomaly identification → competing hypotheses → evidence analysis → causal chain → uncertainty → intervention`

## Modes

- **Heuristic** (default, no API key): scores a domain pattern library against the presented text. It does **not** read ground truth. Chat still asks for missing dump slots.
- **LLM** (if `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` is set): asks a model for structured JSON with ranked hypotheses, evidence, and an intervention, and uses the same router for conversational turns. Falls back to heuristic if parsing fails. Default model: `EPIDEBUG_MODEL=gpt-4o-mini`.

## Human-in-the-loop

`EpistemicDebuggingEngine.open_session` returns a session that supports:

- `chat(session_id, message, force_diagnose=False)` / `open_chat_session(message)`
- `reject_hypothesis(session_id, hypothesis_id, reason)`
- `add_information(session_id, text)`
- `record_followup(session_id, intervention, outcome)`

Each HITL action re-ranks remaining hypotheses with the new evidence. Chat turns persist on `session.messages` (`user` / `assistant` / `system-tool`).

## Mistake awareness

A lead is not settled because the model stated it. After a diagnosis is committed, a separate check compares that claim to the dump. See [awareness.md](awareness.md).

- Standalone: one auditor role, run automatically when `/api/diagnose` or `/api/diagnose-bundle` commits a lead (also after a re-rank).
- Team: `POST /api/sessions/{id}/audit` runs a proposer, a skeptic, and an evidence clerk in separate prompts. The team does not close on an unresolved objection or an unsupported citation.
- A failed check writes `mistake_log`, marks the claim `rejected-by-self`, and immediately checks the replacement lead (up to three passes). The dump can falsify a lead on its own when it already matches the recorded falsifier, or when it denies the mechanism the lead claims. Catalog cases are checked against the visible case record, not the benchmark answer. A follow-up that matches the falsifier does the same. If a model is available it may propose one dump-cited replacement, which is checked again and is not settled. The heuristic path does not need an API key and does not read benchmark labels.

## Evaluation

```bash
python scripts/evaluate_engine.py --split core
python scripts/evaluate_engine.py --split held_out
```

The diagnosis is converted to a `ModelResponse` and scored with `EpiDebugScorer`, including epistemic metrics.
