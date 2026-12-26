# EpiDebug: Evidence-Grounded Diagnosis of Scientific and Engineering Failures

**Punya Malaiya Jain**  
EpiDebug project manuscript · 25 December 2026

## Abstract

Scientific work routinely fails for reasons that are not in the protocol as written: a reagent drifted, an instrument lied, an unwritten step was skipped, or the working hypothesis was wrong. Existing AI evaluations emphasize recall, code, or question answering, and therefore miss this capability. We present EpiDebug, a benchmark and a researcher-facing diagnostic engine for *epistemic debugging*: combining heterogeneous experimental information to produce competing, evidence-grounded causal diagnoses, explicit uncertainty, and follow-up experiments that discriminate remaining hypotheses.

The public corpus now contains **99 YAML cases** across 14 domains, four failure categories, and five information regimes. A deterministic heuristic engine, scored without reading ground truth, reaches a mean primary score of **0.541** on all 99 cases (root cause 0.823, causal chain 0.405, intervention 0.440). Every case receives a root-cause score of at least 0.50. Reference oracles score 0.997; category-only and distractor baselines score 0.002 and 0.035. Closed-model scoring is intentionally omitted from this release because paid evaluation remains gated on explicit spend approval.

## 1. Introduction

Research is iterative. After an unexpected result, a competent investigator does not emit a single narrative. They list anomalies, keep more than one explanation alive, ask what would kill each explanation, and run the cheapest discriminating test. EpiDebug asks whether AI systems can do that, and provides a prototype that keeps the researcher in the loop.

The research questions are:

1. **Diagnosis.** Can a system identify the underlying cause of an unexpected experimental result?
2. **Epistemic reasoning.** Can it distinguish observations, inferences, hypotheses, supporting evidence, contradictory evidence, and uncertainty?
3. **Intervention.** Can it propose follow-ups that efficiently distinguish competing explanations?

EpiDebug is both a scored benchmark and a working diagnostic console. A researcher can dump notes, photos, CAD, logs, and sensor tables; the engine extracts bounded evidence, ranks hypotheses, and supports chat, rejection, added measurements, and follow-up outcomes.

## 2. Related work

EpiDebug sits between scientific question answering, root-cause analysis in operations, and tool-using agents. Unlike SWE-bench, the artifact is not a patch; it is a causal account of a physical, biological, or socio-technical experiment. Unlike MMLU, the required knowledge is local to the case file: telemetry, protocol notes, and context, some of which are red herrings.

A separate multiple-choice Epistemic Debugging Benchmark (`punyajain/epistemic-debugging-benchmark`) tests hypothesis ranking on short evidence summaries. This repository is the long-form failure-diagnosis benchmark: each item is a full experimental record with a gold causal chain and a confirmatory intervention.

## 3. Benchmark

Each case is a YAML object with objective, protocol, telemetry, contextual clues, ground-truth cause, causal chain, intervention, alternatives, and scoring keywords. Four mechanism categories are retained:

| Category | Count | What failed |
|----------|------:|-------------|
| Reagent / material flaw | 24 | Inputs were compromised |
| Instrumentation artifact | 26 | The instrument or measurement lied |
| Protocol / human loophole | 23 | An unwritten or skipped step |
| Flawed hypothesis | 26 | The working science was wrong |

### 3.1 Domains

The 99 cases cover molecular biology (7), chemistry (5), physics (3), engineering (4), biotech (8), clinical (8), software systems (12), manufacturing (12), civil engineering (12), aerospace (7), energy (6), environmental science (4), materials science (6), and robotics (5).

A December 2026 pass closed the previously noted gaps in clinical sample handling, biotech culture QC, and civil nondestructive evaluation, then finished the documented expansion targets: 10 additional software, manufacturing, civil, and clinical/biotech cases relative to the original 30-case starter set, plus 10 expert-level cases where the obvious explanation is wrong.

Representative new cases include:

- **RF-024** K2-EDTA pour-over fakes hyperkalemia and hypocalcemia
- **IN-027** head-based trace sampling drops failing checkout spans
- **RF-027** lean coolant burns a finish while the tool is still sharp
- **RF-028** alkali-silica reactive aggregate map-cracks a damp wall
- **FH-027** a loose accelerometer mount is blamed on a bearing
- **FH-031** reused bottles fake a nitrate runoff spike

### 3.2 Information regimes and splits

| Regime | Count |
|--------|------:|
| complete | 82 |
| incomplete | 6 |
| noisy | 4 |
| distractor-heavy | 4 |
| ambiguous | 3 |

Splits are **core** (19 original starter cases), **development** (38), and **held-out** (42). Incomplete regimes withhold named fields from the model prompt. Ambiguous cases keep a designated scoring target even when a second mechanism remains scientifically live.

Every case is currently `expert_validated: false`. Ground-truth chains are author-assigned composites inspired by public troubleshooting patterns, not peer-reviewed laboratory notebooks.

## 4. Engine

The engine follows a fixed pipeline:

`experiment information → anomaly identification → competing hypotheses → evidence analysis → causal chain → uncertainty → intervention`

A heuristic pattern library scores domain failure modes against the presented text without reading ground truth. When an API key is present, an LLM is asked for the same structured diagnosis and the heuristic path remains the fallback. After ranking, an autonomous self-check compares the draft with evidence spans and numeric range cues. A concrete contradiction can trigger at most two revision rounds. The causal chain then starts with the leading cause, keeps the mechanism steps, and adds up to four observations from the presented record. The intervention names the check and the observation to remeasure.

Sessions support rejection, added information, follow-up outcomes, file dumps, and turn-by-turn chat. Uploads are preprocessed into a bounded `EvidenceExtract` so raw tables, pixels, and meshes stay out of the model context.

The heuristic engine never sees case ids, gold labels, difficulty, or scoring keywords.

## 5. Prototype

A local FastAPI application (`python scripts/serve.py`, `http://127.0.0.1:8000`) lets a researcher load a catalog case or dump a new experiment, inspect ranked hypotheses with evidence for and against, chat, reject a hypothesis, attach more files, and feed a follow-up outcome back into the session. The same app can be deployed on Vercel; session files there are ephemeral.

Contract version for the researcher view is `0.6`. Independent dump-smoke steps are in `TEST.md`.

## 6. Evaluation protocol

Primary score:

**Final = 0.30 × root cause + 0.40 × causal chain + 0.30 × intervention**

This release reports the deterministic scorer (keyword / token overlap). LLM-as-judge scoring is implemented but was not run, because closed-model evaluation is on hold pending spend approval.

Reference models are calibration checks, not LLM results:

| Model | Role |
|-------|------|
| oracle | Emits the gold cause, chain, and intervention |
| partial | Emits a shortened but on-mechanism answer |
| category_only | Names only the failure category |
| distractor | Follows a red herring |

The EpiDebug heuristic engine is scored as a model on the same rubric. Epistemic metrics (evidence grounding, calibration error, confirmation bias, hypothesis diversity, missing-information quality) are reported separately. Self-correction accuracy treats a root-cause score ≥ 0.5 as correct.

## 7. Results

All numbers below are from the heuristic engine and deterministic scorer on 23 December 2026. No API keys were used. The 25 December 2026 release republishes the same 99-case scores and adds the public dataset export and the live catalog deploy.

### 7.1 Reference baselines (n = 99)

| Model | Root | Chain | Intervention | Final |
|-------|-----:|------:|-------------:|------:|
| oracle | 0.990 | 1.000 | 1.000 | 0.997 |
| partial | 1.000 | 0.723 | 0.707 | 0.801 |
| category_only | 0.008 | 0.000 | 0.000 | 0.002 |
| distractor | 0.111 | 0.000 | 0.005 | 0.035 |

The scorer separates a gold answer from a category label or a red herring. That is the minimum required before any model comparison.

### 7.2 Heuristic engine (n = 99)

| Metric | Value |
|--------|------:|
| Mean root-cause score | 0.823 |
| Mean causal-chain score | 0.405 |
| Mean intervention score | 0.440 |
| Mean primary score | 0.541 |
| Mean evidence grounding | 0.529 |
| Cases with root-cause ≥ 0.50 | 99 / 99 |
| Cases with root-cause = 1.00 | 52 / 99 |
| Self-check Acc_0 / Acc_final | 1.00 / 1.00 |
| Self-check net gain | 0.00 |

The self-check confirmed every heuristic draft on this public set: 99 RR transitions, no recoveries, no regressions, and a false-alarm rate of 0. The loop is therefore a safety check on this corpus, not a source of score lift.

### 7.3 Splits, regimes, and categories

| Slice | Mean primary |
|-------|-------------:|
| core (19) | 0.316 |
| development (38) | 0.645 |
| held-out (42) | 0.549 |
| complete | 0.558 |
| incomplete | 0.433 |
| noisy | 0.481 |
| distractor-heavy | 0.562 |
| ambiguous | 0.342 |
| reagent / material flaw | 0.493 |
| instrumentation artifact | 0.522 |
| protocol / human loophole | 0.554 |
| flawed hypothesis | 0.592 |

Development is easier for the heuristic engine than core. That is expected: several newer cases were written against failure modes the pattern library now covers, while core cases often use older, more specific gold wording. Held-out sits between the two.

Ambiguous cases remain the hardest regime (0.342). The engine is rewarded for one designated cause even when a second mechanism is still live.

### 7.4 Where the primary score is lost

Root-cause identification is the strongest component (0.823). Causal-chain scoring is still a token-overlap comparison against each case's gold chain, so a scientifically reasonable mechanism that uses different wording scores low. Intervention scoring likewise rewards overlap with the gold confirmatory experiment. Closing the expansion targets raised the all-case mean from 0.422 on the previous 73-case set to 0.541 on 99 cases, but chain and intervention remain below root cause.

Clinical cases are now the strongest domain slice (0.712, n = 8) because the new pre-analytical patterns match those cases closely. Engineering (0.300) and molecular biology (0.354) remain weaker for the same wording-overlap reason.

## 8. Limitations

- Heuristic patterns cannot cover every domain. A free-form dump that matches no pattern falls back to an underdetermined diagnosis.
- Expert validation of ground-truth chains is still incomplete (`expert_validated: false` on every public case).
- Deterministic chain and intervention scores understate scientific quality when wording differs from the gold text.
- LLM evaluation and LLM-as-judge scoring require API spend and a frozen judge prompt; they are not part of this release.
- Ambiguous cases have a designated scoring target even when a second mechanism remains scientifically live.
- The public set is synthetic. It is a reasoning test, not a substitute for laboratory review.
- Self-check accuracy on this set is saturated at the 0.5 root-cause threshold and should not be read as calibrated confidence. Engine scores are uncalibrated rankings.

## 9. Broader impact

Failed experiments are a large, poorly captured part of the scientific record. A system that exposes evidence and uncertainty can help laboratories reuse that knowledge instead of burying it in notebooks. The same interface is a testbed for studying premature commitment and confirmation bias in AI assistants.

EpiDebug scores must not be used for safety-critical decisions in batteries, pressure systems, medicine, structures, or robotics. A qualified engineer and a discriminating test remain required.

## 10. Public release

The long-form corpus is published as `punyajain/epidebug-failure-diagnosis` on Hugging Face, separate from the older multiple-choice dataset `punyajain/epistemic-debugging-benchmark`. `cases.jsonl` keeps gold labels because the GitHub YAML is already public. `inputs.jsonl` removes `ground_truth` and `scoring` and adds the model prompt. The researcher UI is served at [https://epidebug.vercel.app](https://epidebug.vercel.app). A production function that omits `test_cases/` reports an empty catalog, so the Vercel bundle now includes that directory explicitly.

## 11. Reproducibility

```bash
pip install -e ".[dev,web]"
python scripts/validate_cases.py --all
python -m pytest tests -q
python scripts/evaluate_engine.py --split all -o results/engine_heuristic.json
python scripts/run_reference_models.py --all
python scripts/generate_report.py --input results/engine_heuristic.json --output results/engine_report.html
python scripts/serve.py
```

Code and cases: [https://github.com/Punyajain-cmd/epidebug-failure-diagnosis-benchmark](https://github.com/Punyajain-cmd/epidebug-failure-diagnosis-benchmark)

Dataset: [https://huggingface.co/datasets/punyajain/epidebug-failure-diagnosis](https://huggingface.co/datasets/punyajain/epidebug-failure-diagnosis)

Live UI: [https://epidebug.vercel.app](https://epidebug.vercel.app)

## References

Clayden, Greeves, Warren. *Organic Chemistry*.  
NASA PCoE data set repository; NASA C-MAPSS; AI4I 2020; MetroPT-3; SCANIA Component X; SDNET2018; OpenStack fault-injection traces (see `docs/catalog.yaml` and `docs/data_sources.md`).  
Clinical pre-analytical guidance: EDTA contamination, glycolysis delay, and lipemic indirect-ISE artifact (NCBI clinical laboratory references cited on the new case files).  
NIST nondestructive evaluation notes for rebound hammer, GPR, and ultrasonic pulse velocity.

## Citation

```bibtex
@misc{epidebug2026,
  title={EpiDebug: Evidence-Grounded Diagnosis of Scientific and Engineering Failures},
  author={Jain, Punya Malaiya},
  year={2026},
  url={https://github.com/Punyajain-cmd/epidebug-failure-diagnosis-benchmark}
}
```
