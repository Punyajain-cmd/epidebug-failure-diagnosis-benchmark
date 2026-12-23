# EpiDebug complete project report

**Date:** 23 December 2026 (IST)  
**Repository:** `Punyajain-cmd/epidebug-failure-diagnosis-benchmark`  
**Release contents:** benchmark cases, heuristic/LLM diagnostic engine, researcher UI, tests, evaluation reports, and manuscript.

## What the project is

EpiDebug is a benchmark and a researcher-facing diagnostic system for failed experiments and engineering processes. Each case presents an objective, protocol, telemetry, and contextual clues. The required answer is a root cause, a causal chain, and a confirmatory intervention.

The same engine also accepts a free-form dump: notes, photos, CAD, logs, and sensor files. It ranks competing hypotheses, cites supporting and contradictory evidence, reports missing information, and stays in the loop through chat and human-in-the-loop actions.

## What is complete in this release

| Component | Status |
|-----------|--------|
| 73 validated YAML cases, 14 domains, 4 categories, 5 regimes | Complete |
| Splits: core 19 / development 24 / held-out 30 | Complete |
| Heuristic engine with pattern library, self-check, evidence grounding | Complete |
| Optional OpenAI / Anthropic routing with heuristic fallback | Complete; no paid run in this release |
| Multimodal ingest and bounded evidence extracts | Complete |
| FastAPI researcher UI, chat, HITL, dump fixtures | Complete |
| Deterministic scorer, reference models, HTML reports | Complete |
| Test suite | 257 passed, 1 skipped |
| Manuscript | `paper/draft.md` |

## How to run

```bash
python -m pip install -e ".[dev,web]"
python scripts/validate_cases.py --all
python -m pytest tests -q
python scripts/evaluate_engine.py --split all
python scripts/run_reference_models.py --all
python scripts/generate_report.py --input results/engine_heuristic.json --output results/engine_report.html
python scripts/serve.py
# open http://127.0.0.1:8000
```

## Evaluation snapshot (heuristic, no API key)

| System | Mean primary score |
|--------|-------------------:|
| Oracle reference | 0.996 |
| Partial reference | 0.759 |
| EpiDebug heuristic engine | 0.422 |
| Distractor reference | 0.043 |
| Category-only reference | 0.003 |

Engine component means: root cause **0.771**, causal chain **0.249**, intervention **0.305**. Every public case scores at least 0.50 on root cause.

## Case inventory

73 cases. New in this completion pass:

| ID | Domain | Failure |
|----|--------|---------|
| RF-024 | clinical | EDTA pour-over |
| PL-018 | clinical | delayed glucose separation |
| IN-025 | clinical | lipemic indirect ISE |
| PL-019 | biotech | unverified incubator CO2 |
| RF-025 | biotech | mycoplasma from supplement |
| FH-022 | civil | rebound hammer as strength |
| IN-026 | civil | GPR antenna penetration |
| PL-020 | civil | UPV poor coupling |

## Limits that remain

- Ground-truth chains are not expert-validated.
- Causal-chain and intervention scores still depend on wording overlap with gold text.
- Closed-model and LLM-judge runs were not executed.
- Vercel sessions are ephemeral.
- Scores are uncalibrated and not for safety-critical use.

## Files in this package

- `paper/draft.md` — manuscript
- `paper/PROJECT_REPORT.md` — this report
- `results/engine_report.html` — heuristic evaluation report
- `results/reference_report.html` — reference-model report
- `results/reference/*.json` — oracle / partial / category-only / distractor outputs
- `README.md`, `TEST.md`, `docs/` — usage, dump smoke, scoring, engine, security, Vercel
