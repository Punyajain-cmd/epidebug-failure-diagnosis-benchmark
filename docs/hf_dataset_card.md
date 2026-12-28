---
license: apache-2.0
task_categories:
  - question-answering
  - text-generation
language:
  - en
tags:
  - benchmark
  - scientific-reasoning
  - root-cause-analysis
  - epistemic-debugging
pretty_name: EpiDebug long-form failure diagnosis
size_categories:
  - n<1K
---

# EpiDebug long-form failure diagnosis

EpiDebug asks a model to diagnose why a scientific experiment or engineering process failed. Each record is a long-form case: objective, protocol, telemetry, and contextual clues. The required answer is a root cause, a causal chain, and a confirmatory intervention.

This dataset is the **120-case YAML corpus** from [epidebug-failure-diagnosis-benchmark](https://github.com/Punyajain-cmd/epidebug-failure-diagnosis-benchmark). It is a different release from the older multiple-choice set `punyajain/epistemic-debugging-benchmark`.

## Files

| File | Contents |
| --- | --- |
| `cases.jsonl` | Full case records, including `ground_truth` and `scoring` |
| `inputs.jsonl` | The same cases with `ground_truth` and `scoring` removed, plus the text `prompt` shown to a model |
| `splits.json` | `core`, `development`, and `held_out` membership |
| `summary.json` | Case counts by split and domain |

## Splits

| Split | Cases | Intended use |
| --- | ---: | --- |
| core | 19 | Stable reference slice |
| development | 49 | Iteration and debugging |
| held_out | 52 | Final comparison |

Gold labels are public because the GitHub corpus is public. Held-out still means the slice reserved for a final score, not a secret test set.

## Scoring

The repository scorer weights root cause 30%, causal chain 40%, and intervention 30%. A deterministic heuristic engine, scored without reading ground truth, reaches a mean primary score of 0.701 on all 120 cases. The original 99-case slice remains at 0.638. Closed-model scores are not part of this release.

## Limits

- Cases are synthetic. They test diagnostic reasoning; they are not laboratory review.
- `expert_validated` is false on every public case.
- Chain and intervention scores depend on wording overlap with the gold text.
- Do not use these scores for safety-critical decisions.

## Citation

```bibtex
@misc{epidebug2026,
  title={EpiDebug: Evidence-Grounded Diagnosis of Scientific and Engineering Failures},
  author={Jain, Punya Malaiya},
  year={2026},
  url={https://github.com/Punyajain-cmd/epidebug-failure-diagnosis-benchmark}
}
```

Live researcher UI: [https://epidebug.vercel.app](https://epidebug.vercel.app)
