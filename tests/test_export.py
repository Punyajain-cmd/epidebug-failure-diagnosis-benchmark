"""Public dataset export must keep gold labels out of the model-facing file."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.export_hf_dataset import export


def test_export_writes_public_inputs_without_gold(tmp_path: Path):
    summary = export(tmp_path)
    assert summary["cases"] == 120
    assert summary["splits"] == {"core": 19, "development": 49, "held_out": 52}
    assert summary["expert_validated"] == 0

    cases = [json.loads(line) for line in (tmp_path / "cases.jsonl").read_text(encoding="utf-8").splitlines()]
    inputs = [json.loads(line) for line in (tmp_path / "inputs.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(cases) == len(inputs) == 120
    assert "ground_truth" in cases[0]
    assert all("ground_truth" not in row and "scoring" not in row for row in inputs)
    assert all(row["prompt"].startswith("# Experimental Failure Analysis") for row in inputs)
    assert (tmp_path / "README.md").is_file()
    assert (tmp_path / "splits.json").is_file()
