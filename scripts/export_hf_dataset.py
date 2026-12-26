#!/usr/bin/env python3
"""Export the public EpiDebug corpus for a Hugging Face dataset release.

Writes three JSONL files and copies the dataset card:

- ``cases.jsonl`` — full records, including ground truth, matching the GitHub YAML
- ``inputs.jsonl`` — model-facing records with ground truth and scoring removed
- ``splits.json`` — split membership from ``test_cases/splits.yaml``

The older multiple-choice dataset ``punyajain/epistemic-debugging-benchmark`` is a
different corpus. This export is the long-form 99-case YAML benchmark.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import yaml

from epidebug.schema import TestCase

ROOT = Path(__file__).resolve().parent.parent
CASES = ROOT / "test_cases"
CARD = ROOT / "docs" / "hf_dataset_card.md"


def _dump_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def export(output: Path) -> dict:
    cases = TestCase.load_all(CASES)
    if len(cases) != 99:
        raise SystemExit(f"expected 99 cases, loaded {len(cases)}")

    output.mkdir(parents=True, exist_ok=True)
    full_rows = []
    input_rows = []
    for case in cases:
        record = case.model_dump(mode="json")
        full_rows.append(record)
        public = dict(record)
        public.pop("ground_truth", None)
        public.pop("scoring", None)
        public["prompt"] = case.to_prompt()
        input_rows.append(public)

    _dump_jsonl(output / "cases.jsonl", full_rows)
    _dump_jsonl(output / "inputs.jsonl", input_rows)

    splits = yaml.safe_load((CASES / "splits.yaml").read_text(encoding="utf-8"))
    (output / "splits.json").write_text(
        json.dumps(splits, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    if CARD.exists():
        shutil.copyfile(CARD, output / "README.md")

    summary = {
        "cases": len(cases),
        "splits": dict(Counter(case.split.value for case in cases)),
        "domains": dict(Counter(case.domain.value for case in cases)),
        "expert_validated": sum(1 for case in cases if case.expert_validated),
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=ROOT / "dist" / "hf-dataset",
        help="Directory to write the dataset files",
    )
    args = parser.parse_args()
    summary = export(args.output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
