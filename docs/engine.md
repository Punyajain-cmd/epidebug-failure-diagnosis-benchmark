# Epistemic Debugging Engine

The engine implements the workflow from the research plan:

`experiment information → anomaly identification → competing hypotheses → evidence analysis → causal chain → uncertainty → intervention`

## Modes

- **Heuristic** (default, no API key): scores a domain pattern library against the presented text. It does **not** read ground truth. After the self-check, the causal chain starts with the leading cause, keeps the mechanism steps, and adds up to four observations from the presented record. The intervention names the check and the observation to remeasure. Chat still asks for missing dump slots.
- **LLM** (if `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` is set): asks a model for structured JSON with ranked hypotheses, evidence, and an intervention, and uses the same router for conversational turns. Falls back to heuristic if parsing fails. Default model: `EPIDEBUG_MODEL=gpt-4o-mini`. `OPENAI_BASE_URL` (or `EPIDEBUG_OPENAI_BASE_URL`) points that OpenAI client at a compatible server (vLLM, SGLang, llama.cpp). `https` URLs are allowed; `http` is only allowed on loopback. A rejected URL disables the OpenAI route instead of falling through to the public API.

## Autonomous self-check

Every diagnosis then runs a self-verification pass with no extra human step. The deterministic checker compares the draft to evidence spans, numeric range cues, and competing pattern priors. A claim is contradicted only when it blames a specific quantity (temperature, pressure, torque, voltage, speed, flow, load, pH, moisture, or tool wear) and the record shows that same quantity inside its stated range. A different quantity being in spec does not count. It flags a closed set of defects (direct contradiction, ignored disconfirming data, an unsupported leap, overconfidence under conflicting evidence, a better-supported alternative). A clean, well-supported draft is confirmed and left unchanged. If the blamed quantity is ruled out and no better grounded cause is available, the contradicted cause is withdrawn rather than restated.

If a defect is concrete, one revision round (two at most) re-ranks from the evidence. `EPIDEBUG_SELF_CORRECTION_ROUNDS` may lower the count; it cannot raise it past `MAX_SELF_CORRECTION_ROUNDS` (2). The loop also stops on a repeated `(hypothesis, defect)` pair, invalid verifier JSON, a weaker follow-on defect, a rejected revision, the wall-clock budget, or a denied LLM charge.

An optional LLM verifier may only return `verified`, `defect_code`, and `evidence_ids`. It cannot name a replacement cause. Drafts, critiques, and evidence are untrusted on every round (fresh delimiter id, `clean()`). The prompt receives an opaque case reference, not `RF-001`-style ids, gold labels, difficulty, or domain. The trace on `diagnosis.self_correction` keeps the initial draft, the mistakes with cited spans, the rationale, the final draft, and per-round fields (`confidence`, `verifier_flag_mistake`, `defect_code`, `finding_codes`, `cited_evidence`, `changed_diagnosis`, `wall_ms`, `parse_ok`). Existing diagnosis fields stay the final answer.

```bash
python scripts/evaluate_engine.py --split core --trajectories results/selfcorr_train.jsonl
```

The JSON report adds `selfcorr_metrics` (`Acc_0`, `Acc_final`, `Net_Gain`, `Recovery_Rate`, `Regression_Rate`, mistake-detection precision/recall/F1/FAR, Brier and ECE before vs after) and per-case transition labels (`RR`, `RW`, `WR`, `WW_same`, `WW_diff`). The JSONL export allows only the `core` and `development` splits. Any other split is refused, as is a public split whose id, tags, source, or `eval_set` mentions `nc26`, `adv_v1`, `adv_v2`, `adv_v3`, `adv_dev_v4`, `adv_dev_v5`, `para_probe_v1`, `adv_ext_v1`, `rfd_private`, or `test_private`. Transition labels are stored under `metadata` and are not written into the critique or the corrected completion. The file does not contain ground-truth text.

## Mistake awareness

A lead is not settled because the model stated it. After the self-check commits a lead, a separate check compares that claim to the dump. See [awareness.md](awareness.md).

- Standalone: one auditor role, run automatically when a session commits a lead (also after a re-rank).
- Team: `POST /api/sessions/{id}/audit` runs a proposer, a skeptic, and an evidence clerk in separate prompts. The team does not close on an unresolved objection or an unsupported citation.
- A failed check writes `mistake_log`, marks the claim rejected by the self-audit, and immediately checks the replacement lead (up to three passes). Observed results can falsify a lead on their own when they already match the recorded falsifier, or when the dump denies the mechanism the lead claims. A protocol step that only plans the check is not that observation. Catalog cases are checked against the visible case record, not the benchmark answer. A follow-up that matches the falsifier does the same. The heuristic path does not need an API key and does not read benchmark labels.

## Human-in-the-loop

`EpistemicDebuggingEngine.open_session` returns a session that supports:

- `chat(session_id, message, force_diagnose=False)` / `open_chat_session(message)`
- `reject_hypothesis(session_id, hypothesis_id, reason)`
- `add_information(session_id, text)`
- `record_followup(session_id, intervention, outcome)`

Each HITL action re-ranks remaining hypotheses with the new evidence. Chat turns persist on `session.messages` (`user` / `assistant` / `system-tool`).

## Evaluation

```bash
python scripts/evaluate_engine.py --split core
python scripts/evaluate_engine.py --split held_out
```

The diagnosis is converted to a `ModelResponse` and scored with `EpiDebugScorer`, including epistemic metrics.
