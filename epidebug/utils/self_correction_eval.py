"""Self-correction metrics and training-trajectory export.

Accuracy uses the deterministic root-cause score. A case counts as correct
when that score is at least ``CORRECT_THRESHOLD`` (0.5). Transition labels:

- ``RR`` initial right, final right
- ``RW`` initial right, final wrong (regression)
- ``WR`` initial wrong, final right (recovery)
- ``WW_same`` both wrong, same cause
- ``WW_diff`` both wrong, different cause

``Acc_0`` and ``Acc_final`` are fractions. ``Net_Gain = (WR - RW) / N``,
``Recovery_Rate = WR / (WR + WW_same + WW_diff)``,
``Regression_Rate = RW / (RR + RW)``.

Mistake detection treats "initial answer wrong" as the gold mistake and
"any round flagged a mistake" as the prediction.

Held-out splits and private sets are scored when you ask for them, but
:func:`export_trajectories` writes only the public ``core`` and ``development``
splits, and refuses every other split. Named private sets (NC26, adv_v1/v2/v3,
adv_dev_v4/v5, para_probe_v1, adv_ext_v1, rfd_private, test_private) are refused
even if someone labels them ``core``. Trajectories do not include ground-truth
text. Gold-derived transition labels stay in ``metadata`` and are not copied
into the critique or the corrected completion.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from epidebug.schema import Diagnosis, DraftSnapshot, ModelResponse, TestCase
from epidebug.scoring import EpiDebugScorer

CORRECT_THRESHOLD = 0.5
ALLOWED_EXPORT_SPLITS = frozenset({"core", "development"})
DENY_MARKERS = (
    "nc26",
    "adv_v1",
    "adv_v2",
    "adv_v3",
    "adv_dev_v4",
    "adv_dev_v5",
    "para_probe_v1",
    "adv_ext_v1",
    "rfd_private",
    "test_private",
    "held_out",
    "held-out",
    "do_not_train",
)
_STOP = {
    "the", "a", "an", "is", "was", "were", "are", "in", "on", "at", "to", "for",
    "of", "and", "or", "but", "it", "its", "this", "that", "with", "from", "by",
}


def _split_value(case: Any) -> str:
    split = getattr(case, "split", "")
    return str(getattr(split, "value", split) or "")


def _identity(case: Any) -> str:
    tags = getattr(case, "tags", None) or []
    parts = [
        str(getattr(case, "id", "") or ""),
        str(getattr(case, "eval_set", "") or ""),
        str(getattr(case, "source", "") or ""),
        " ".join(str(tag) for tag in tags),
    ]
    return " ".join(parts).lower()


def training_export_allowed(case: Any) -> bool:
    """Allow only public core/development rows that match no private-set marker.

    Unknown splits are refused. A deny-list marker on the id, tags, source, or
    eval_set refuses the row even when the split name is public.
    """
    if _split_value(case).lower() not in ALLOWED_EXPORT_SPLITS:
        return False
    ident = _identity(case)
    return not any(marker in ident for marker in DENY_MARKERS)


def _tokens(text: str) -> set[str]:
    import re

    return {t for t in re.findall(r"[a-z0-9]+", (text or "").lower()) if t not in _STOP and len(t) > 2}


def same_cause(a: str, b: str) -> bool:
    if (a or "").strip().lower() == (b or "").strip().lower():
        return True
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return False
    return len(ta & tb) / len(ta | tb) >= 0.8


def _draft(diagnosis: Diagnosis, which: str) -> DraftSnapshot:
    trace = diagnosis.self_correction
    if trace is None:
        from epidebug.engine.self_check import snapshot

        return snapshot(diagnosis)
    return trace.initial_draft if which == "initial" else trace.final_diagnosis


def _response(case: TestCase, draft: DraftSnapshot, model_name: str) -> ModelResponse:
    chain = list(draft.causal_chain) or ["No chain"]
    return ModelResponse(
        model_name=model_name,
        test_case_id=case.id,
        mode="text",
        root_cause=draft.leading_cause or draft.root_cause or "",
        causal_chain=chain,
        intervention=draft.intervention or "",
        confidence=draft.confidence,
    )


def _correct(case: TestCase, draft: DraftSnapshot, scorer: EpiDebugScorer) -> bool:
    score = scorer.score_deterministic(case, _response(case, draft, "epidebug-selfcorr"))
    return float(score.root_cause_score.score) >= CORRECT_THRESHOLD


def transition_label(initial_ok: bool, final_ok: bool, initial_cause: str, final_cause: str) -> str:
    if initial_ok and final_ok:
        return "RR"
    if initial_ok and not final_ok:
        return "RW"
    if not initial_ok and final_ok:
        return "WR"
    if same_cause(initial_cause, final_cause):
        return "WW_same"
    return "WW_diff"


def evaluate_diagnosis(case: TestCase, diagnosis: Diagnosis, scorer: EpiDebugScorer | None = None) -> dict[str, Any]:
    """One selfcorr row. Does not read ground truth inside the diagnosis trace."""
    scorer = scorer or EpiDebugScorer()
    initial = _draft(diagnosis, "initial")
    final = _draft(diagnosis, "final")
    initial_ok = _correct(case, initial, scorer)
    final_ok = _correct(case, final, scorer)
    trace = diagnosis.self_correction
    rounds = [item.model_dump(mode="json") for item in (trace.rounds if trace else [])]
    flagged = any(bool(item.get("verifier_flag_mistake")) for item in rounds)
    label = transition_label(initial_ok, final_ok, initial.leading_cause, final.leading_cause)
    return {
        "case_id": case.id,
        "split": _split_value(case),
        "initial": initial.model_dump(mode="json"),
        "final": final.model_dump(mode="json"),
        "stop_reason": trace.stop_reason if trace else "",
        "transition": label,
        "rounds": rounds,
        "flagged": flagged,
        "initial_correct": initial_ok,
        "final_correct": final_ok,
        "confidence_initial": float(initial.confidence or 0.0),
        "confidence_final": float(final.confidence or 0.0),
        "occurred": bool(trace.occurred) if trace else False,
        "export_allowed": training_export_allowed(case),
    }


def _safe_div(num: float, den: float) -> float | None:
    if den <= 0:
        return None
    return num / den


def brier(pairs: Iterable[tuple[float, int]]) -> float | None:
    rows = list(pairs)
    if not rows:
        return None
    return sum((conf - y) ** 2 for conf, y in rows) / len(rows)


def expected_calibration_error(pairs: Iterable[tuple[float, int]], n_bins: int = 10) -> float | None:
    rows = list(pairs)
    if not rows:
        return None
    bins: list[list[tuple[float, int]]] = [[] for _ in range(n_bins)]
    for conf, y in rows:
        clipped = min(0.999999, max(0.0, float(conf)))
        bins[min(n_bins - 1, int(clipped * n_bins))].append((clipped, y))
    total = len(rows)
    error = 0.0
    for bucket in bins:
        if not bucket:
            continue
        acc = sum(y for _, y in bucket) / len(bucket)
        avg = sum(conf for conf, _ in bucket) / len(bucket)
        error += (len(bucket) / total) * abs(acc - avg)
    return error


def _prf(tp: int, fp: int, fn: int) -> dict[str, float | None]:
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    if precision is None or recall is None or (precision + recall) == 0:
        f1 = None
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1}


def summarize_selfcorr(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate Acc, gain, recovery, regression, detection, and calibration."""
    n = len(rows)
    counts = {name: 0 for name in ("RR", "RW", "WR", "WW_same", "WW_diff")}
    for row in rows:
        label = row.get("transition") or ""
        if label in counts:
            counts[label] += 1
    rr, rw, wr = counts["RR"], counts["RW"], counts["WR"]
    ww_same, ww_diff = counts["WW_same"], counts["WW_diff"]
    tp = fp = fn = tn = 0
    before: list[tuple[float, int]] = []
    after: list[tuple[float, int]] = []
    for row in rows:
        gold = not bool(row.get("initial_correct"))
        pred = bool(row.get("flagged"))
        if pred and gold:
            tp += 1
        elif pred and not gold:
            fp += 1
        elif not pred and gold:
            fn += 1
        else:
            tn += 1
        before.append((float(row.get("confidence_initial") or 0.0), 1 if row.get("initial_correct") else 0))
        after.append((float(row.get("confidence_final") or 0.0), 1 if row.get("final_correct") else 0))
    detection = _prf(tp, fp, fn)
    detection["far"] = _safe_div(fp, fp + tn)
    detection["tp"] = tp
    detection["fp"] = fp
    detection["fn"] = fn
    detection["tn"] = tn
    return {
        "n": n,
        "counts": counts,
        "Acc_0": _safe_div(rr + rw, n),
        "Acc_final": _safe_div(rr + wr, n),
        "Net_Gain": _safe_div(wr - rw, n),
        "Recovery_Rate": _safe_div(wr, wr + ww_same + ww_diff),
        "Regression_Rate": _safe_div(rw, rr + rw),
        "mistake_detection": detection,
        "brier_initial": brier(before),
        "brier_final": brier(after),
        "ece_initial": expected_calibration_error(before),
        "ece_final": expected_calibration_error(after),
    }


def trajectory_row(row: dict[str, Any], trace_mistakes: list[dict] | None = None, rationale: str = "") -> dict[str, Any]:
    """Training row: initial mistake, critique, corrected reasoning.

    ``metadata.transition`` is a scorer field. It is not part of the critique
    or the corrected completion, so a later SFT formatter can drop metadata
    without leaving a gold label in the prompt or the target.
    """
    critique = {
        "stop_reason": row.get("stop_reason"),
        "mistakes": trace_mistakes or [],
        "rationale": rationale,
        "rounds": row.get("rounds") or [],
    }
    return {
        "case_id": row.get("case_id"),
        "split": row.get("split"),
        "initial": row.get("initial"),
        "critique": critique,
        "corrected": row.get("final"),
        "metadata": {"transition": row.get("transition")},
    }


def export_trajectories(
    items: Iterable[tuple[Any, dict[str, Any]]],
    path: str | Path,
) -> dict[str, int]:
    """Write JSONL for exportable cases only. Held-out / NC26 / adv_v2 are skipped."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    excluded = 0
    with dest.open("w", encoding="utf-8") as handle:
        for case, row in items:
            if not training_export_allowed(case) or not row.get("export_allowed", True):
                excluded += 1
                continue
            mistakes = row.get("mistakes") or []
            payload = trajectory_row(row, mistakes, row.get("revision_rationale") or "")
            if "ground_truth" in payload or "ground_truth" in json.dumps(payload.get("critique", {})):
                excluded += 1
                continue
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
            written += 1
    return {"written": written, "excluded": excluded}
