# EpiDebug complete project report

**Date:** 25 December 2026 (IST)  
**Repository:** `Punyajain-cmd/epidebug-failure-diagnosis-benchmark`  
**Release contents:** benchmark cases, heuristic/LLM diagnostic engine, researcher UI, tests, evaluation reports, and manuscript.

## What the project is

EpiDebug is a benchmark and a researcher-facing diagnostic system for failed experiments and engineering processes. Each case presents an objective, protocol, telemetry, and contextual clues. The required answer is a root cause, a causal chain, and a confirmatory intervention.

The same engine also accepts a free-form dump: notes, photos, CAD, logs, and sensor files. It ranks competing hypotheses, cites supporting and contradictory evidence, reports missing information, and stays in the loop through chat and human-in-the-loop actions.

## What is complete in this release

| Component | Status |
|-----------|--------|
| 99 validated YAML cases, 14 domains, 4 categories, 5 regimes | Complete |
| Splits: core 19 / development 38 / held-out 42 | Complete |
| Documented expansion targets | Complete |
| Heuristic engine with pattern library, self-check, evidence grounding | Complete |
| Optional OpenAI / Anthropic routing with heuristic fallback | Complete; no paid run in this release |
| Multimodal ingest and bounded evidence extracts | Complete |
| FastAPI researcher UI, chat, HITL, dump fixtures | Complete |
| Deterministic scorer, reference models, HTML reports | Complete |
| Test suite | 273 passed, 1 skipped |
| Manuscript | `paper/draft.md` |
| Public dataset export | `python scripts/export_hf_dataset.py` |
| Live catalog deploy | Vercel function includes `test_cases/` |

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
| Oracle reference | 0.997 |
| Partial reference | 0.801 |
| EpiDebug heuristic engine | 0.541 |
| Distractor reference | 0.035 |
| Category-only reference | 0.002 |

Engine component means: root cause **0.823**, causal chain **0.405**, intervention **0.440**. Every public case scores at least 0.50 on root cause.

## Case inventory

99 cases. The documented expansion targets in `docs/data_sources.md` are now met:

| Target | Status |
|--------|--------|
| 10 additional software/system cases | software_systems now 12 (was 2 in the starter set) |
| 10 additional manufacturing cases | manufacturing now 12 (was 2) |
| 10 additional civil/structural cases | civil_engineering now 12 (was 2) |
| 10 additional clinical/biotech cases | clinical + biotech now 16 (was 6) |
| 10 expert-level cases where the obvious explanation is wrong | 10 cases marked `difficulty: expert` |

New in this expansion-completion pass:

| ID | Domain | Failure |
|----|--------|---------|
| IN-027 | software | head sampling dropped error spans |
| PL-021 | software | liveness probe timeout restarts |
| FH-023 | software | cache stampede blamed on the database |
| RF-026 | software | stale CA bundle |
| IN-028 | software | coarse histogram buckets |
| PL-022 | software | canary flag left on |
| IN-029 | manufacturing | CMM stylus used after a crash |
| PL-023 | manufacturing | skipped first-article inspection |
| RF-027 | manufacturing | lean coolant concentration |
| FH-024 | manufacturing | SPC wrong subgroup size |
| IN-030 | manufacturing | laser tracker without atmosphere compensation |
| PL-024 | civil | forms stripped before cure strength |
| RF-028 | civil | alkali-silica reactive aggregate |
| FH-025 | civil | deflection treated as strength failure |
| IN-031 | civil | strain-gauge waterproofing leak |
| IN-032 | clinical | icteric Jaffe creatinine |
| RF-029 | clinical | expired immunoassay calibrator |
| PL-025 | clinical | prolonged tourniquet |
| PL-026 | biotech | culture kept past passage limit |
| FH-026 | biotech | over-confluence mistaken for contamination |
| FH-027 | aerospace | loose accelerometer blamed on a bearing |
| FH-028 | energy | hot storage fade blamed on cycling |
| FH-029 | robotics | wheel slip blamed on the map |
| FH-030 | chemistry | leftover Boc blamed on the catalyst |
| FH-031 | environmental | bottle contamination blamed on runoff |
| FH-032 | materials | hardness scale mix-up |

## Public distribution

- GitHub: `Punyajain-cmd/epidebug-failure-diagnosis-benchmark`
- Hugging Face: `punyajain/epidebug-failure-diagnosis` (long-form 99-case corpus)
- Researcher UI: `https://epidebug.vercel.app`
- The older Hugging Face set `punyajain/epistemic-debugging-benchmark` remains the separate multiple-choice release

## Limits that remain

- Ground-truth chains are not expert-validated.
- Causal-chain and intervention scores still depend on wording overlap with gold text.
- Closed-model and LLM-judge runs were not executed.
- Vercel sessions are ephemeral.
- Scores are uncalibrated and not for safety-critical use.

## Files in this package

- `paper/draft.md` — manuscript
- `docs/hf_dataset_card.md` — Hugging Face dataset card
- `scripts/export_hf_dataset.py` — public JSONL export
- `paper/PROJECT_REPORT.md` — this report
- `results/engine_report.html` — heuristic evaluation report
- `results/reference_report.html` — reference-model report
- `results/reference/*.json` — oracle / partial / category-only / distractor outputs
- `README.md`, `TEST.md`, `docs/` — usage, dump smoke, scoring, engine, security, Vercel
