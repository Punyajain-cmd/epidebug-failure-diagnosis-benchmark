"""External mistake-awareness loop.

The model that produced a diagnosis does not gain an internal error signal.
Awareness is a second step:

1. Commit the lead together with a falsifier (what would show the claim is wrong).
2. Run an independent check against the experiment dump and the session history.
3. If that check lands, force a correction state: keep the failed claim visible
   as rejected-by-self, log the mistake, and name the next check.

Saying a claim once does not settle it. ``settled`` stays false.

The heuristic checks do not read benchmark labels. They use the diagnosis just
produced, the experiment dump, and the session mistake log. When an LLM client
is passed and marked available, the same roles may call it. An LLM reply cannot
erase a heuristic finding. Silence is not agreement.
"""

from __future__ import annotations

import json
import re
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import wraps
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, model_validator

from epidebug.engine.budget import llm_call_allowed
from epidebug.engine.ingest import artifact_blob
from epidebug.schema import Diagnosis, EvidenceItem, ExperimentInput, Hypothesis, InterventionPlan

MECHANISM = "external_epistemic_loop"
MECHANISM_NOTE = (
    "Awareness here is an external epistemic loop, not an internal error signal "
    "in the model. The system commits a claim together with what would falsify "
    "it, a separate role checks that claim against the dump, and a failed check "
    "forces a correction state. Saying the claim once does not settle it."
)

PROPOSER_INSTRUCTIONS = (
    "You are the proposer, in your own context. State the committed lead, "
    "the evidence items it uses, and what would falsify it. Do not attack or "
    "defend. Do not add facts that are not in the claim package."
)
SKEPTIC_INSTRUCTIONS = (
    "You are the skeptic, in your own context. Attack the committed lead. "
    "Produce the strongest objection grounded in the dump and the claim, or "
    "explicitly say that you have no unresolved objection. Silence is not "
    "agreement. Do not average your view with the proposer."
)
CLERK_INSTRUCTIONS = (
    "You are the evidence clerk, in your own context. Check each cited "
    "evidence item against the experiment dump only. Flag citations the dump "
    "does not support. Do not decide the root cause and do not use hidden "
    "benchmark labels."
)
CORRECTOR_INSTRUCTIONS = (
    "You are correcting your own previous lead, in a separate step from the "
    "diagnosis that produced it. The external check already rejected that claim. "
    "You have no internal error signal. Propose one replacement that uses only "
    "facts in the dump excerpt. Do not restate the rejected claim. If the dump "
    "does not support a replacement, set cannot_revise true. Return JSON only."
)
AUDITOR_INSTRUCTIONS = (
    "You are an independent auditor in a separate role from the diagnoser. "
    "Attack the committed lead. Look for a contradiction with the dump, "
    "overconfidence on thin support, an ignored anomaly, a missing dump slot "
    "the lead depends on, a causal chain that names the opposite of the "
    "observed outcome, a citation the dump does not contain, or a follow-up "
    "that matches the falsifier recorded with the claim. You have no "
    "internal error signal. Compare the claim to the dump and that falsifier only."
)

NO_STANDING_LEAD = "No standing lead after self-audit."
MAX_AUDIT_PASSES = 3

_STOP = {
    "the", "a", "an", "is", "was", "were", "are", "in", "on", "at", "to", "for",
    "of", "and", "or", "but", "it", "its", "this", "that", "with", "from", "by",
    "as", "be", "has", "had", "have", "not", "no", "do", "did", "does", "will",
    "would", "can", "could", "may", "might", "into", "than", "then", "after",
    "before", "over", "under", "out", "up", "down",
}

# Opposite outcome words. A clash is an attack only when the claim takes one
# side and the dumped outcome takes the other.
_POLES = (
    ("undersize", "oversize"),
    ("undersized", "oversized"),
)

_SLOT_CUES = {
    "cad": (r"\bcad revision\b", r"\bstep file\b", r"\bthe cad shows\b"),
    "logs": (r"\balarm log\b", r"\bconsole log\b", r"\bmachine log\b"),
    "sensors": (r"\bsensor csv\b", r"\bthermistor csv\b", r"\btelemetry file\b"),
    "photos": (r"\bthe photo shows\b", r"\bphotograph shows\b"),
}

FindingCode = Literal[
    "contradiction",
    "thin_support",
    "ignored_anomaly",
    "missing_slot",
    "chain_gap",
    "unsupported_citation",
    "repeat_mistake",
    "falsifier_hit",
    "already_falsified",
    "ignored_contradiction",
    "llm_objection",
]


class AuditFinding(BaseModel):
    """One attack that landed. This is a check result, not a model feeling."""

    code: FindingCode
    claim: str
    why_it_fails: str
    severity: float = Field(0.5, ge=0, le=1)
    source_role: str = "auditor"


class RoleStatement(BaseModel):
    """One role's own instructions and statement. Roles do not share a transcript."""

    role: Literal["auditor", "proposer", "skeptic", "evidence_clerk"]
    instructions: str
    content: str
    unresolved_objection: str = ""
    unsupported_citations: list[str] = Field(default_factory=list)


class AuditReport(BaseModel):
    """Result of an external check. ``settled`` is always false."""

    mechanism: Literal["external_epistemic_loop"] = MECHANISM
    mechanism_note: str = MECHANISM_NOTE
    external_check: bool = True
    mode: Literal["standalone", "team"] = "standalone"
    committed_claim: str = ""
    falsifier: str = ""
    confidence_before: float = 0.0
    hypothesis_id: str = ""
    triggered: bool = False
    correction_state: str = "not_run"
    claim_standing: bool = False
    settled: bool = False
    team_closed: Optional[bool] = None
    dump_checked: bool = False
    findings: list[AuditFinding] = Field(default_factory=list)
    roles: list[RoleStatement] = Field(default_factory=list)
    next_check: str = ""
    revised_lead: str = ""
    prior_retractions: list[str] = Field(default_factory=list)
    pass_index: int = 1
    passes_run: int = 1
    timestamp: str = ""

    @model_validator(mode="after")
    def _never_settled_by_one_commit(self) -> "AuditReport":
        self.settled = False
        return self


class MistakeRecord(BaseModel):
    """A claim the external check already rejected. Kept so it is not repeated."""

    claim: str
    why_it_fails: str
    confidence_before: float = 0.0
    hypothesis_id: str = ""
    source: Literal["standalone", "team"] = "standalone"
    next_check: str = ""
    finding_codes: list[str] = Field(default_factory=list)
    timestamp: str = ""


# Scoped to one audit invocation, including all of its passes.
_audit_refused: ContextVar[Optional[list[bool]]] = ContextVar(
    "epidebug_audit_refused", default=None
)


def _audit_scope(func):
    """Keep the rest of an audit on heuristics once its budget refuses a call."""

    @wraps(func)
    def wrapper(*args, **kwargs):
        if _audit_refused.get() is not None:
            return func(*args, **kwargs)
        token = _audit_refused.set([False])
        try:
            return func(*args, **kwargs)
        finally:
            _audit_refused.reset(token)

    return wrapper


@_audit_scope
def run_standalone_audit(
    diagnosis: Diagnosis,
    experiment: ExperimentInput | None,
    mistake_log: list[MistakeRecord] | None = None,
    session: Any = None,
    llm: Any = None,
) -> AuditReport:
    """Attack a committed lead from a separate auditor role."""
    return _run(
        "standalone",
        diagnosis,
        experiment,
        mistake_log=mistake_log,
        session=session,
        llm=llm,
    )


@_audit_scope
def run_team_audit(
    diagnosis: Diagnosis,
    experiment: ExperimentInput | None,
    mistake_log: list[MistakeRecord] | None = None,
    session: Any = None,
    llm: Any = None,
) -> AuditReport:
    """Proposer, skeptic, and evidence clerk in separate contexts.

    The team does not close while the skeptic has an unresolved objection or
    the clerk flags a citation the dump does not support. Disagreement forces
    correction. It is not averaged away.
    """
    return _run(
        "team",
        diagnosis,
        experiment,
        mistake_log=mistake_log,
        session=session,
        llm=llm,
    )


def apply_standalone_audit(session: Any, llm: Any = None) -> Any:
    """Audit the committed lead, then the lead that replaces it, up to a few passes."""
    return _apply_passes(session, "standalone", llm)


def apply_team_audit(session: Any, llm: Any = None) -> Any:
    """Run the three-role audit. A replacement lead is checked before the team closes."""
    return _apply_passes(session, "team", llm)


@_audit_scope
def _apply_passes(session: Any, mode: Literal["standalone", "team"], llm: Any) -> Any:
    """Keep checking the current lead until it stands, nothing remains, or the cap hits.

    One retraction is not awareness of the next claim. The promoted hypothesis
    is attacked in the same turn. ``last_audit`` is that latest check.
    ``prior_retractions`` lists claims this invocation already withdrew.
    """
    runner = run_standalone_audit if mode == "standalone" else run_team_audit
    trail: list[AuditReport] = []
    retracted: list[str] = []
    for index in range(1, MAX_AUDIT_PASSES + 1):
        _retain_self_rejections(session)
        diagnosis = session.diagnosis
        if diagnosis is None or not _committable(diagnosis.leading_cause):
            if mode == "team" and not trail:
                report = AuditReport(
                    mode="team",
                    committed_claim=(diagnosis.leading_cause if diagnosis else ""),
                    triggered=False,
                    correction_state="not_run",
                    claim_standing=False,
                    team_closed=False,
                    next_check="Commit a lead from the dump before running another audit.",
                    timestamp=_now(),
                )
                session.last_audit = report
                _remember_audit(session, report)
            break
        claim_now = (diagnosis.leading_cause or "").strip()
        if any(_same_claim(claim_now, previous) for previous in retracted):
            break
        report = runner(
            diagnosis,
            session.experiment,
            mistake_log=list(session.mistake_log or []),
            session=session,
            llm=llm,
        )
        report.pass_index = index
        apply_correction(session, report, llm=llm)
        trail.append(report)
        if not report.triggered:
            break
        retracted.append(report.committed_claim)
        revised = (report.revised_lead or "").strip()
        if (
            not revised
            or revised.startswith(NO_STANDING_LEAD)
            or _same_claim(revised, report.committed_claim)
        ):
            break
    if trail:
        final = trail[-1]
        final.prior_retractions = list(retracted)
        final.passes_run = len(trail)
        session.last_audit = final
        _remember_audit(session, *trail)
    return session


def _remember_audit(session: Any, *reports: AuditReport) -> None:
    existing = list(getattr(session, "audit_trail", None) or [])
    session.audit_trail = (existing + list(reports))[-12:]


@_audit_scope
def apply_correction(session: Any, audit: AuditReport, llm: Any = None) -> Any:
    """Record a failed claim and retract it, or leave a standing lead unsettled."""
    audit.settled = False
    audit.timestamp = audit.timestamp or _now()
    diagnosis: Diagnosis | None = session.diagnosis
    if not audit.triggered:
        if audit.correction_state != "not_run":
            audit.correction_state = "standing"
            audit.claim_standing = _committable(audit.committed_claim)
            if audit.claim_standing:
                session.correction_state = "standing"
        audit.revised_lead = diagnosis.leading_cause if diagnosis else ""
        if not audit.next_check:
            audit.next_check = _standing_next_check(audit.falsifier)
        session.last_audit = audit
        return session

    why = _why_from(audit)
    failed = _hypothesis_by_id(diagnosis, audit.hypothesis_id, audit.committed_claim)
    if failed is not None:
        failed.status = "rejected"
        failed.rejected_reason = "rejected-by-self: " + why[:400]
        failed.posterior = 0.0
        failed.score = min(float(failed.score or 0.0), 0.05)
        session.rejected[failed.id] = failed.rejected_reason

    if not _already_logged(session.mistake_log, audit.committed_claim, audit.hypothesis_id):
        session.mistake_log.append(
            MistakeRecord(
                claim=audit.committed_claim,
                why_it_fails=why,
                confidence_before=float(audit.confidence_before or 0.0),
                hypothesis_id=audit.hypothesis_id or (failed.id if failed else ""),
                source=audit.mode,
                next_check="",
                finding_codes=[f.code for f in audit.findings],
                timestamp=_now(),
            )
        )

    revised = _revise_ranking(diagnosis, audit, why)
    model_lead = _install_model_correction(session, audit, llm)
    if model_lead:
        revised = model_lead
    audit.revised_lead = revised
    audit.correction_state = "corrected"
    audit.claim_standing = False
    audit.next_check = _corrected_next_check(revised, audit.falsifier)
    if session.mistake_log:
        session.mistake_log[-1].next_check = audit.next_check
        # If this pass did not append, the matching older row still needs the latest check.
        for row in session.mistake_log:
            if _same_claim(row.claim, audit.committed_claim) or (
                audit.hypothesis_id and row.hypothesis_id == audit.hypothesis_id
            ):
                row.next_check = audit.next_check
    session.correction_state = "corrected"
    session.last_audit = audit
    return session


def serialize_audit(session: Any) -> dict[str, Any]:
    """Additive view payload. Missing audit means the check has not run."""
    audit = getattr(session, "last_audit", None)
    if audit is None:
        return {
            "mechanism": MECHANISM,
            "mechanism_note": MECHANISM_NOTE,
            "external_check": True,
            "ran": False,
            "mode": None,
            "committed_claim": "",
            "falsifier": "",
            "confidence_before": None,
            "hypothesis_id": "",
            "triggered": False,
            "correction_state": getattr(session, "correction_state", "not_run"),
            "claim_standing": False,
            "settled": False,
            "team_closed": None,
            "dump_checked": False,
            "findings": [],
            "roles": [],
            "next_check": "",
            "revised_lead": "",
            "timestamp": "",
        }
    data = audit.model_dump(mode="json")
    data["ran"] = True
    data["settled"] = False
    return data


def serialize_mistakes(session: Any) -> list[dict[str, Any]]:
    return [row.model_dump(mode="json") for row in (getattr(session, "mistake_log", None) or [])]


def _run(
    mode: Literal["standalone", "team"],
    diagnosis: Diagnosis,
    experiment: ExperimentInput | None,
    *,
    mistake_log: list[MistakeRecord] | None,
    session: Any,
    llm: Any,
) -> AuditReport:
    claim = (diagnosis.leading_cause or "").strip() if diagnosis else ""
    if not _committable(claim):
        return AuditReport(
            mode=mode,
            committed_claim=claim,
            triggered=False,
            correction_state="not_run",
            claim_standing=False,
            team_closed=False if mode == "team" else None,
            next_check="Commit a lead from the dump before running another audit.",
            timestamp=_now(),
        )

    dump = _dump_text(experiment, session)
    dump_available = bool(dump.strip())
    outcome = _outcome_text(experiment)
    if not outcome.strip() and session is not None:
        outcome = str(getattr(session, "case_record", "") or "")
    observed = _observed_text(experiment, session)
    lead = _select_lead(diagnosis)
    hid = lead.id if lead is not None else ""
    chain = _chain_of(diagnosis, lead)
    citations = _citations(lead)
    confidence = _confidence(diagnosis, lead)
    falsifier = _falsifier(diagnosis, lead)
    findings: list[AuditFinding] = []

    findings.extend(_falsifier_findings(session, diagnosis, lead, claim, mode))
    if observed.strip():
        findings.extend(
            _already_falsified_findings(diagnosis, lead, claim, observed, "", mode)
        )

    if _repeats(mistake_log, claim, hid):
        findings.append(
            AuditFinding(
                code="repeat_mistake",
                claim=claim,
                why_it_fails=(
                    "This claim repeats a mistake already in the session log. "
                    "A confident restatement is not new evidence."
                ),
                severity=0.95,
                source_role="skeptic" if mode == "team" else "auditor",
            )
        )

    if dump_available:
        clash = _pole_clash(claim + "\n" + "\n".join(chain), outcome)
        if clash:
            claimed_pole, dumped_pole = clash
            quote = _line_with(outcome, dumped_pole)
            why = (
                f'The lead asserts "{claimed_pole}" but the dump records "{dumped_pole}"'
                + (f': "{quote}"' if quote else ".")
            )
            findings.append(
                AuditFinding(
                    code="contradiction",
                    claim=claim,
                    why_it_fails=why,
                    severity=0.9,
                    source_role="skeptic" if mode == "team" else "auditor",
                )
            )
        findings.extend(
            _chain_findings(chain, experiment, confidence, claim, mode, outcome)
        )
        findings.extend(
            _ignored_contradiction_findings(lead, dump, chain, confidence, claim, mode)
        )
        findings.extend(
            _citation_findings(citations, dump, claim, mode)
        )
        supported = [
            text for text in citations if text.strip() and _citation_supported(text, dump)
        ]
        if confidence >= 0.8 and not supported:
            findings.append(
                AuditFinding(
                    code="thin_support",
                    claim=claim,
                    why_it_fails=(
                        f"Confidence {confidence:.2f} has no citation the dump actually supports."
                    ),
                    severity=0.75,
                    source_role="skeptic" if mode == "team" else "auditor",
                )
            )
        findings.extend(
            _ignored_anomaly_findings(diagnosis, citations, chain, confidence, claim, mode)
        )
        findings.extend(_missing_slot_findings(experiment, claim, chain, citations, mode))
    elif confidence >= 0.8 and not citations:
        findings.append(
            AuditFinding(
                code="thin_support",
                claim=claim,
                why_it_fails=(
                    f"Confidence {confidence:.2f} cites no evidence. "
                    "There is no dump on the session to justify that confidence."
                ),
                severity=0.75,
                source_role="skeptic" if mode == "team" else "auditor",
            )
        )

    _maybe_add_llm_objection(
        findings,
        llm=llm,
        mode=mode,
        system=AUDITOR_INSTRUCTIONS if mode == "standalone" else SKEPTIC_INSTRUCTIONS,
        payload=_llm_payload(claim, falsifier, citations, outcome, dump),
    )
    if mode == "team" and llm is not None:
        # Separate calls. Their transcripts are not concatenated.
        _call_role(llm, PROPOSER_INSTRUCTIONS, _llm_payload(claim, falsifier, citations, outcome, dump))
        _call_role(llm, CLERK_INSTRUCTIONS, _llm_payload(claim, falsifier, citations, outcome, dump))

    return _report_from(
        mode=mode,
        claim=claim,
        falsifier=falsifier,
        confidence=confidence,
        hypothesis_id=hid,
        findings=findings,
        dump_available=dump_available,
        citations=citations,
    )


def _report_from(
    *,
    mode: str,
    claim: str,
    falsifier: str,
    confidence: float,
    hypothesis_id: str,
    findings: list[AuditFinding],
    dump_available: bool,
    citations: list[str],
) -> AuditReport:
    triggered = bool(findings)
    if mode == "team":
        team_closed: Optional[bool] = bool(dump_available) and not triggered
    else:
        team_closed = None
    skeptic_bits = [f for f in findings if f.code != "unsupported_citation"]
    clerk_bits = [f for f in findings if f.code == "unsupported_citation"]
    unsupported = [text for text in _citation_texts(clerk_bits) if text]
    if mode == "standalone":
        roles = [
            RoleStatement(
                role="auditor",
                instructions=AUDITOR_INSTRUCTIONS,
                content=_auditor_content(findings),
                unresolved_objection=" ".join(f.why_it_fails for f in findings)[:800],
                unsupported_citations=unsupported,
            )
        ]
    else:
        roles = [
            RoleStatement(
                role="proposer",
                instructions=PROPOSER_INSTRUCTIONS,
                content=_proposer_content(claim, citations, falsifier),
            ),
            RoleStatement(
                role="skeptic",
                instructions=SKEPTIC_INSTRUCTIONS,
                content=_skeptic_content(skeptic_bits, dump_available),
                unresolved_objection=" ".join(f.why_it_fails for f in skeptic_bits)[:800],
            ),
            RoleStatement(
                role="evidence_clerk",
                instructions=CLERK_INSTRUCTIONS,
                content=_clerk_content(clerk_bits, citations, dump_available),
                unsupported_citations=unsupported,
            ),
        ]
    return AuditReport(
        mode=mode,  # type: ignore[arg-type]
        committed_claim=claim,
        falsifier=falsifier,
        confidence_before=round(float(confidence), 3),
        hypothesis_id=hypothesis_id,
        triggered=triggered,
        correction_state="correction_required" if triggered else "standing",
        claim_standing=not triggered,
        team_closed=team_closed,
        dump_checked=dump_available,
        findings=findings,
        roles=roles,
        next_check=_standing_next_check(falsifier) if not triggered else "",
        timestamp=_now(),
    )


def _auditor_content(findings: list[AuditFinding]) -> str:
    if not findings:
        return (
            "Independent audit found no attack that lands. "
            "The claim may stand for now. It is not settled."
        )
    detail = " ".join(f.why_it_fails for f in findings)
    return _cap("Independent audit attacks the lead. " + detail)


def _proposer_content(claim: str, citations: list[str], falsifier: str) -> str:
    evidence = "; ".join(citations[:6]) if citations else "(none cited)"
    return _cap(
        f"Committed lead: {claim}\n"
        f"Evidence used: {evidence}\n"
        f"Falsifier: {falsifier}\n"
        "This commit is not a settled conclusion."
    )


def _skeptic_content(findings: list[AuditFinding], dump_available: bool) -> str:
    if findings:
        return _cap("Unresolved objection: " + " ".join(f.why_it_fails for f in findings))
    if not dump_available:
        return (
            "No unresolved objection can be shown from an attached dump, "
            "because no dump is on the session. This does not settle the claim."
        )
    return (
        "No unresolved objection. The lead was attacked against the dump: "
        "no decisive contradiction, the causal chain does not name the opposite "
        "outcome, and the claim does not repeat a logged mistake."
    )


def _clerk_content(
    findings: list[AuditFinding],
    citations: list[str],
    dump_available: bool,
) -> str:
    if not dump_available:
        return (
            "No experiment dump is attached, so cited evidence was not compared "
            "to source text. This is not an unsupported-citation finding and it "
            "is not agreement."
        )
    if findings:
        quoted = "; ".join(_citation_texts(findings)[:6])
        return _cap("Unsupported citation: " + quoted)
    if not citations:
        return (
            "The lead cites no evidence items. There is nothing to verify. "
            "This is not support."
        )
    return "Checked each cited evidence item against the dump. No unsupported citation."


def _llm_payload(
    claim: str,
    falsifier: str,
    citations: list[str],
    outcome: str,
    dump: str,
) -> dict[str, Any]:
    return {
        "committed_claim": claim,
        "falsifier": falsifier,
        "cited_evidence": citations[:8],
        "unexpected_outcome": outcome[:1000],
        "dump_excerpt": dump[:4000],
        "return_json": {
            "cannot_object": True,
            "objection": "",
        },
    }


def _maybe_add_llm_objection(
    findings: list[AuditFinding],
    *,
    llm: Any,
    mode: str,
    system: str,
    payload: dict[str, Any],
) -> None:
    data = _call_role(llm, system, payload)
    text = _llm_objection(data)
    if not text:
        return
    findings.append(
        AuditFinding(
            code="llm_objection",
            claim=str(payload.get("committed_claim") or ""),
            why_it_fails=text,
            severity=0.65,
            source_role="skeptic" if mode == "team" else "auditor",
        )
    )


def _call_role(llm: Any, system: str, payload: dict[str, Any]) -> dict[str, Any] | None:
    if llm is None or not getattr(llm, "available", False):
        return None
    complete_json = getattr(llm, "complete_json", None)
    if not callable(complete_json):
        return None
    refused = _audit_refused.get()
    if refused is not None and refused[0]:
        return None
    if not llm_call_allowed():
        if refused is not None:
            refused[0] = True
        return None
    prompt = (
        "Use only the dump excerpt and the committed claim. "
        "Do not invent measurements. Return JSON only.\n"
        + json.dumps(payload)
    )
    try:
        data = complete_json(prompt, system)
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def _llm_objection(data: dict[str, Any] | None) -> str:
    if not data or data.get("cannot_object") is True:
        return ""
    text = str(data.get("objection") or data.get("why_it_fails") or "").strip()
    if len(text) < 20:
        return ""
    low = text.lower()
    if "no unresolved objection" in low:
        return ""
    if low in {"none", "no", "n/a", "cannot object", "no objection"}:
        return ""
    return text[:500]


def _falsifier_findings(
    session: Any,
    diagnosis: Diagnosis,
    lead: Hypothesis | None,
    claim: str,
    mode: str,
) -> list[AuditFinding]:
    """A follow-up that matches the falsifier is a mistake, without a reviewer verdict.

    The outcome is compared to the prediction the system wrote down when it
    committed the claim. Overlap with ``predicted_if_false``, and not with
    ``predicted_if_true``, is the signal.
    """
    if session is None:
        return []
    followups = list(getattr(session, "followups", None) or [])
    if not followups:
        return []
    plan = diagnosis.recommended_intervention
    if plan is None:
        return []
    target = (plan.target_hypothesis_id or "").strip()
    lead_id = lead.id if lead is not None else ""
    if target and lead_id and target != lead_id:
        return []
    false_text = (plan.predicted_if_false or "").strip()
    true_text = (plan.predicted_if_true or "").strip()
    outcome = (followups[-1].outcome or "").strip()
    if len(false_text) < 12 or len(outcome) < 12:
        return []
    false_score = _overlap(outcome, false_text)
    true_score = _overlap(outcome, true_text) if true_text else 0.0
    shared = set(_content_tokens(outcome)) & set(_content_tokens(false_text))
    if len(shared) < 3 or false_score < 0.5 or false_score <= true_score + 0.15:
        return []
    role = "skeptic" if mode == "team" else "auditor"
    return [
        AuditFinding(
            code="falsifier_hit",
            claim=claim,
            why_it_fails=(
                "The follow-up outcome matches the falsifier recorded with this "
                f'claim, not the result the claim predicted. Outcome: "{_cap(outcome, 180)}". '
                f'Falsifier: "{_cap(false_text, 180)}".'
            ),
            severity=0.92,
            source_role=role,
        )
    ]


def _already_falsified_findings(
    diagnosis: Diagnosis,
    lead: Hypothesis | None,
    claim: str,
    dump: str,
    outcome: str,
    mode: str,
) -> list[AuditFinding]:
    """Observed results already match the falsifier written down with this claim.

    No follow-up and no reviewer are required. The prediction for "true" must
    fit the observations worse than the prediction for "false", and the words
    that distinguish the falsifier must actually appear in those results.
    Protocol plans and objectives are not observations.
    """
    plan = diagnosis.recommended_intervention
    if plan is None:
        return []
    target = (plan.target_hypothesis_id or "").strip()
    lead_id = lead.id if lead is not None else ""
    if target and lead_id and target != lead_id:
        return []
    false_text = (plan.predicted_if_false or "").strip()
    true_text = (plan.predicted_if_true or "").strip()
    if len(false_text) < 12:
        return []
    if "revised lead" in false_text.lower():
        return []
    record = "\n".join(part for part in (dump, outcome) if part)
    false_tokens = set(_content_tokens(false_text))
    true_tokens = set(_content_tokens(true_text))
    distinctive = false_tokens - true_tokens
    if len(distinctive) < 2:
        return []
    record_tokens = set(_content_tokens(record))
    hits = distinctive & record_tokens
    # Every word that separates the falsifier from the "true" prediction
    # has to be in the observations. A partial noun overlap is not a result.
    if len(hits) < 2 or hits != distinctive:
        return []
    false_score = _overlap(false_text, record)
    true_score = _overlap(true_text, record) if true_text else 0.0
    if false_score < 0.55 or false_score <= true_score + 0.12:
        return []
    role = "skeptic" if mode == "team" else "auditor"
    shown = ", ".join(sorted(hits)[:6])
    return [
        AuditFinding(
            code="already_falsified",
            claim=claim,
            why_it_fails=(
                "The dump already matches the falsifier recorded with this claim, "
                "without a new measurement or a reviewer. Distinctive falsifier "
                f'terms in the record: {shown}. Falsifier: "{_cap(false_text, 180)}".'
            ),
            severity=0.9,
            source_role=role,
        )
    ]


def _install_model_correction(session: Any, audit: AuditReport, llm: Any) -> str:
    """Ask the model for one dump-grounded replacement, then leave it to be re-checked.

    A reply that restates the rejected claim, or cites text the dump does not
    contain, is ignored. The heuristic ranking remains if the model cannot revise.
    """
    diagnosis: Diagnosis | None = getattr(session, "diagnosis", None)
    if diagnosis is None or llm is None or not getattr(llm, "available", False):
        return ""
    dump = _dump_text(getattr(session, "experiment", None), session)
    if not dump.strip():
        return ""
    data = _call_role(
        llm,
        CORRECTOR_INSTRUCTIONS,
        {
            "rejected_claim": audit.committed_claim,
            "why_it_failed": _why_from(audit),
            "dump_excerpt": dump[:4000],
            "return_json": {
                "cannot_revise": True,
                "statement": "",
                "causal_chain": [],
                "supporting_evidence": [],
            },
        },
    )
    if not data or data.get("cannot_revise") is True:
        return ""
    statement = str(data.get("statement") or "").strip()
    if len(statement) < 20 or _same_claim(statement, audit.committed_claim):
        return ""
    citations = [
        str(item).strip()
        for item in (data.get("supporting_evidence") or [])
        if str(item).strip()
    ]
    supported = [text for text in citations if _citation_supported(text, dump)]
    if not supported:
        return ""
    chain = [str(step).strip() for step in (data.get("causal_chain") or []) if str(step).strip()]
    replacement = Hypothesis(
        id="self_correction",
        statement=statement,
        score=0.45,
        posterior=0.45,
        status="active",
        supporting_evidence=[EvidenceItem(statement=text) for text in supported[:4]],
        causal_chain=chain[:6],
    )
    diagnosis.hypotheses = [h for h in diagnosis.hypotheses if h.id != replacement.id]
    active = [h for h in diagnosis.hypotheses if h.status == "active"]
    rejected = [h for h in diagnosis.hypotheses if h.status != "active"]
    diagnosis.hypotheses = [replacement] + active + rejected
    diagnosis.leading_cause = replacement.statement
    diagnosis.leading_causal_chain = list(replacement.causal_chain)
    if diagnosis.uncertainty is not None:
        diagnosis.uncertainty.confidence = 0.45
        diagnosis.uncertainty.competing_count = len(active) + 1
        note = diagnosis.uncertainty.note or ""
        diagnosis.uncertainty.note = _cap(
            "Self-correction proposed a replacement from the dump. It is not settled. " + note,
            500,
        )
    diagnosis.recommended_intervention = InterventionPlan(
        description="Check the replacement against the dump before treating it as the lead.",
        target_hypothesis_id=replacement.id,
        predicted_if_true="A measurement matches the replacement and not the retracted claim.",
        predicted_if_false="The revised lead is absent from the dump or contradicts it.",
        diagnostic_power=0.4,
    )
    return replacement.statement


_DENIAL = re.compile(
    r"\b(within spec|was new|is new|fresh|not|never|absent|unchanged|normal|did not|without)\b",
    re.IGNORECASE,
)


def _ignored_contradiction_findings(
    lead: Hypothesis | None,
    dump: str,
    chain: list[str],
    confidence: float,
    claim: str,
    mode: str,
) -> list[AuditFinding]:
    """A lead that still stands after the dump denies its own mechanism is a mistake.

    The denial has to be in the record, and it has to be about the same
    mechanism the lead claims. An unrelated negative line is not enough.
    """
    if lead is None or confidence < 0.5 or not dump.strip():
        return []
    mechanism = set(_content_tokens(claim + " " + " ".join(chain)))
    if not mechanism:
        return []
    role = "skeptic" if mode == "team" else "auditor"
    found: list[AuditFinding] = []
    for item in lead.contradictory_evidence or []:
        text = (item.statement or "").strip()
        if not text or not _citation_supported(text, dump):
            continue
        if not _DENIAL.search(text):
            continue
        shared = mechanism & set(_content_tokens(text))
        if not shared:
            continue
        found.append(
            AuditFinding(
                code="ignored_contradiction",
                claim=claim,
                why_it_fails=(
                    "The lead kept a mechanism the dump denies. "
                    f'Contradicting record: "{_cap(text, 180)}". '
                    f"Shared terms: {', '.join(sorted(shared)[:6])}."
                ),
                severity=0.88,
                source_role=role,
            )
        )
    return found


def _chain_findings(
    chain: list[str],
    experiment: ExperimentInput | None,
    confidence: float,
    claim: str,
    mode: str,
    outcome_text: str = "",
) -> list[AuditFinding]:
    outcome = (experiment.unexpected_outcome if experiment else "") or ""
    if not outcome.strip():
        outcome = outcome_text or ""
    outcome = outcome.strip()
    role = "skeptic" if mode == "team" else "auditor"
    if not outcome:
        return []
    if not chain and confidence >= 0.8:
        return [
            AuditFinding(
                code="chain_gap",
                claim=claim,
                why_it_fails=(
                    "The causal chain is empty, so it does not reach the observed "
                    f'outcome "{_cap(outcome, 180)}".'
                ),
                severity=0.8,
                source_role=role,
            )
        ]
    if not chain:
        return []
    clash = _pole_clash(chain[-1], outcome)
    if not clash:
        return []
    claimed_pole, dumped_pole = clash
    return [
        AuditFinding(
            code="chain_gap",
            claim=claim,
            why_it_fails=(
                f'The causal chain ends at "{claimed_pole}" and does not reach the '
                f'observed outcome, which records "{dumped_pole}": "{_cap(outcome, 180)}".'
            ),
            severity=0.85,
            source_role=role,
        )
    ]


def _citation_findings(
    citations: list[str],
    dump: str,
    claim: str,
    mode: str,
) -> list[AuditFinding]:
    role = "evidence_clerk" if mode == "team" else "auditor"
    found: list[AuditFinding] = []
    for text in citations:
        if not text.strip():
            continue
        if _citation_supported(text, dump):
            continue
        found.append(
            AuditFinding(
                code="unsupported_citation",
                claim=claim,
                why_it_fails=f'Cited evidence is not in the dump: "{_cap(text, 180)}"',
                severity=0.9,
                source_role=role,
            )
        )
    return found


def _ignored_anomaly_findings(
    diagnosis: Diagnosis,
    citations: list[str],
    chain: list[str],
    confidence: float,
    claim: str,
    mode: str,
) -> list[AuditFinding]:
    if confidence < 0.85:
        return []
    blob = " ".join([claim, " ".join(chain), " ".join(citations)])
    role = "skeptic" if mode == "team" else "auditor"
    found: list[AuditFinding] = []
    for anomaly in diagnosis.anomalies or []:
        if (anomaly.source or "") == "objective":
            continue
        if anomaly.name in {"stated_failure", "unexpected_outcome"}:
            continue
        if float(anomaly.severity or 0) < 0.75:
            continue
        description = anomaly.description or ""
        if _overlap(description, blob) >= 0.2:
            continue
        found.append(
            AuditFinding(
                code="ignored_anomaly",
                claim=claim,
                why_it_fails=(
                    f'Anomaly "{anomaly.name}" is not addressed by the lead: '
                    f'"{_cap(description, 160)}".'
                ),
                severity=0.7,
                source_role=role,
            )
        )
    return found


def _missing_slot_findings(
    experiment: ExperimentInput | None,
    claim: str,
    chain: list[str],
    citations: list[str],
    mode: str,
) -> list[AuditFinding]:
    if experiment is None:
        return []
    from epidebug.engine.present import coverage_from_experiment

    coverage = {row["id"]: bool(row["present"]) for row in coverage_from_experiment(experiment)}
    blob = "\n".join([claim, "\n".join(chain), "\n".join(citations)]).lower()
    role = "skeptic" if mode == "team" else "auditor"
    found: list[AuditFinding] = []
    for slot, patterns in _SLOT_CUES.items():
        if coverage.get(slot, False):
            continue
        for pattern in patterns:
            if re.search(pattern, blob):
                found.append(
                    AuditFinding(
                        code="missing_slot",
                        claim=claim,
                        why_it_fails=(
                            f"The lead depends on the {slot} slot, and that slot "
                            "is not in the dump."
                        ),
                        severity=0.7,
                        source_role=role,
                    )
                )
                break
    return found


def _revise_ranking(diagnosis: Diagnosis | None, audit: AuditReport, why: str) -> str:
    if diagnosis is None:
        return ""
    active = [h for h in diagnosis.hypotheses if h.status == "active"]
    rejected = [h for h in diagnosis.hypotheses if h.status != "active"]
    active.sort(key=lambda h: (float(h.posterior or 0), float(h.score or 0)), reverse=True)
    diagnosis.hypotheses = active + rejected
    prefix = "Self-audit retracted the previous lead (external check). "
    if active:
        nxt = active[0]
        diagnosis.leading_cause = nxt.statement
        diagnosis.leading_causal_chain = list(nxt.causal_chain)
        diagnosis.uncertainty.confidence = round(float(nxt.posterior or nxt.score or 0), 3)
        diagnosis.uncertainty.competing_count = len(active)
        revised = nxt.statement
    else:
        diagnosis.leading_cause = NO_STANDING_LEAD
        diagnosis.leading_causal_chain = []
        diagnosis.uncertainty.confidence = 0.0
        diagnosis.uncertainty.competing_count = 0
        revised = ""
    note = (prefix + (diagnosis.uncertainty.note or "")).strip()
    diagnosis.uncertainty.note = _cap(note, 500)
    _retarget_intervention(diagnosis, audit, active)
    return revised


def _retarget_intervention(
    diagnosis: Diagnosis,
    audit: AuditReport,
    active: list[Hypothesis],
) -> None:
    plan = diagnosis.recommended_intervention
    failed_id = audit.hypothesis_id
    diagnosis.alternative_interventions = [
        item
        for item in diagnosis.alternative_interventions
        if item.target_hypothesis_id != failed_id
    ]
    if not active:
        if plan is not None and plan.target_hypothesis_id == failed_id:
            diagnosis.recommended_intervention = None
        return
    if plan is None or plan.target_hypothesis_id == failed_id:
        diagnosis.recommended_intervention = InterventionPlan(
            description=_corrected_next_check(active[0].statement, audit.falsifier),
            target_hypothesis_id=active[0].id,
            predicted_if_true="The revised lead's signature shows up in a new measurement.",
            predicted_if_false="The revised lead does not survive the next measurement.",
            diagnostic_power=0.45,
        )


def _retain_self_rejections(session: Any) -> None:
    """Put previously retracted claims back on the list if a re-rank dropped them."""
    diagnosis = getattr(session, "diagnosis", None)
    if diagnosis is None:
        return
    present = {h.id for h in diagnosis.hypotheses}
    for record in list(getattr(session, "mistake_log", None) or []):
        hid = (record.hypothesis_id or "").strip()
        if not hid or hid in present:
            continue
        diagnosis.hypotheses.append(
            Hypothesis(
                id=hid,
                statement=record.claim,
                status="rejected",
                rejected_reason="rejected-by-self: " + (record.why_it_fails or "")[:400],
                score=0.0,
                posterior=0.0,
            )
        )
        present.add(hid)
        rejected = getattr(session, "rejected", None)
        if isinstance(rejected, dict) and hid not in rejected:
            rejected[hid] = "rejected-by-self: " + (record.why_it_fails or "")[:400]


def _dump_text(experiment: ExperimentInput | None, session: Any) -> str:
    parts: list[str] = []
    if experiment is not None:
        parts.extend(
            [
                experiment.title,
                experiment.domain or "",
                f"Objective: {experiment.objective}" if experiment.objective else "",
                (
                    f"Unexpected outcome: {experiment.unexpected_outcome}"
                    if experiment.unexpected_outcome
                    else ""
                ),
                f"Setup: {experiment.setup_description}" if experiment.setup_description else "",
            ]
        )
        if experiment.materials:
            parts.append("Materials: " + "; ".join(experiment.materials))
        if experiment.processing:
            parts.append("Processing / how it was made: " + "; ".join(experiment.processing))
        parts.extend(experiment.protocol)
        parts.extend(experiment.telemetry_notes)
        parts.extend(experiment.contextual_clues)
        parts.extend(experiment.extra_information)
        for artifact in experiment.artifacts:
            parts.append(artifact_blob(artifact))
    if session is not None:
        record = str(getattr(session, "case_record", "") or "").strip()
        if record and record not in parts:
            parts.append(record)
        for note in getattr(session, "extra_information", []) or []:
            if note and note not in parts:
                parts.append(str(note))
        for item in getattr(session, "followups", []) or []:
            parts.append(f"Follow-up: {item.intervention} -> {item.outcome}")
        for event in getattr(session, "history", []) or []:
            if isinstance(event, dict) and event.get("information"):
                parts.append(str(event["information"]))
    return "\n".join(p for p in parts if p)


def _observed_text(experiment: ExperimentInput | None, session: Any) -> str:
    """Results that can already match a falsifier. Plans and objectives cannot."""
    parts: list[str] = []
    if experiment is not None:
        if experiment.unexpected_outcome:
            parts.append(experiment.unexpected_outcome)
        parts.extend(experiment.telemetry_notes)
        parts.extend(experiment.extra_information)
        for artifact in experiment.artifacts:
            parts.append(artifact_blob(artifact))
    if session is not None:
        record = str(getattr(session, "observed_record", "") or "").strip()
        if record:
            parts.append(record)
        for note in getattr(session, "extra_information", []) or []:
            if note:
                parts.append(str(note))
        for item in getattr(session, "followups", []) or []:
            if item.outcome:
                parts.append(item.outcome)
    return "\n".join(p for p in parts if p)


def _outcome_text(experiment: ExperimentInput | None) -> str:
    if experiment is None:
        return ""
    parts = [
        experiment.unexpected_outcome,
        experiment.setup_description,
        " ".join(experiment.telemetry_notes),
        " ".join(experiment.contextual_clues),
        " ".join(experiment.materials),
        " ".join(experiment.processing),
        " ".join(experiment.protocol),
    ]
    return "\n".join(p for p in parts if p)


def _select_lead(diagnosis: Diagnosis | None) -> Hypothesis | None:
    if diagnosis is None:
        return None
    cause = (diagnosis.leading_cause or "").strip()
    active = [h for h in diagnosis.hypotheses if h.status == "active"]
    for hyp in active:
        if hyp.statement.strip() == cause:
            return hyp
    if cause:
        for hyp in active:
            statement = hyp.statement.strip()
            if len(statement) >= 40 and cause.startswith(statement[:60]):
                return hyp
    if active:
        return active[0]
    if diagnosis.hypotheses:
        return diagnosis.hypotheses[0]
    return None


def _hypothesis_by_id(
    diagnosis: Diagnosis | None,
    hypothesis_id: str,
    claim: str,
) -> Hypothesis | None:
    if diagnosis is None:
        return None
    if hypothesis_id:
        for hyp in diagnosis.hypotheses:
            if hyp.id == hypothesis_id:
                return hyp
    target = (claim or "").strip()
    for hyp in diagnosis.hypotheses:
        if hyp.statement.strip() == target:
            return hyp
    return _select_lead(diagnosis)


def _chain_of(diagnosis: Diagnosis, lead: Hypothesis | None) -> list[str]:
    if lead is not None and lead.causal_chain:
        return [step for step in lead.causal_chain if step]
    return [step for step in (diagnosis.leading_causal_chain or []) if step]


def _citations(lead: Hypothesis | None) -> list[str]:
    if lead is None:
        return []
    return [item.statement.strip() for item in lead.supporting_evidence if item.statement.strip()]


def _confidence(diagnosis: Diagnosis, lead: Hypothesis | None) -> float:
    reported = float(diagnosis.uncertainty.confidence or 0) if diagnosis.uncertainty else 0.0
    if reported > 0:
        return reported
    if lead is not None:
        return float(lead.posterior or lead.score or 0)
    return 0.0


def _falsifier(diagnosis: Diagnosis, lead: Hypothesis | None) -> str:
    plan = diagnosis.recommended_intervention
    if plan and (plan.predicted_if_false or "").strip():
        return plan.predicted_if_false.strip()
    if lead and lead.missing_information:
        return (
            "The claim fails if this missing check goes the other way: "
            + lead.missing_information[0]
        )
    if plan and (plan.description or "").strip():
        return "The claim fails if this follow-up does not match the lead: " + plan.description.strip()
    return (
        "The claim fails if a dumped measurement contradicts it or a cited "
        "figure is absent from the dump."
    )


def _citation_supported(statement: str, dump: str) -> bool:
    text = (statement or "").strip()
    if not text or not dump.strip():
        return not bool(text)
    if _squash(text) in _squash(dump):
        return True
    dump_l = dump.lower()
    numbers = re.findall(r"\d+(?:\.\d+)?", text)
    if any(number not in dump_l for number in numbers):
        return False
    tokens = _content_tokens(text)
    if not tokens:
        return True
    if len(tokens) < 2:
        return tokens[0] in dump_l
    hits = sum(1 for token in tokens if token in dump_l)
    return hits / len(tokens) >= 0.6


def _pole_clash(claim: str, dump: str) -> tuple[str, str] | None:
    claim_l = (claim or "").lower()
    dump_l = (dump or "").lower()
    if not claim_l.strip() or not dump_l.strip():
        return None
    for left, right in _POLES:
        claim_left = _has_word(claim_l, left)
        claim_right = _has_word(claim_l, right)
        dump_left = _has_word(dump_l, left)
        dump_right = _has_word(dump_l, right)
        if claim_left and not claim_right and dump_right and not dump_left:
            return left, right
        if claim_right and not claim_left and dump_left and not dump_right:
            return right, left
    return None


def _has_word(text: str, word: str) -> bool:
    return re.search(rf"\b{re.escape(word)}\b", text) is not None


def _line_with(text: str, needle: str) -> str:
    for line in (text or "").splitlines():
        if _has_word(line.lower(), needle):
            return line.strip()[:220]
    return ""


def _content_tokens(text: str) -> list[str]:
    return [
        token
        for token in re.findall(r"[a-z0-9]+", text.lower())
        if token not in _STOP and len(token) > 2
    ]


def _overlap(needle: str, hay: str) -> float:
    tokens = _content_tokens(needle)
    if not tokens:
        return 1.0
    hay_set = set(_content_tokens(hay))
    return sum(1 for token in tokens if token in hay_set) / len(tokens)


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def _norm_claim(text: str) -> str:
    low = (text or "").lower()
    low = re.sub(r"observed cues:.*$", "", low).strip()
    low = re.sub(r"[^a-z0-9\s]", " ", low)
    return " ".join(low.split())


def _same_claim(a: str, b: str) -> bool:
    left, right = _norm_claim(a), _norm_claim(b)
    if not left or not right:
        return False
    if left == right:
        return True
    if len(left) >= 40 and len(right) >= 40 and (left in right or right in left):
        return True
    ta = {token for token in left.split() if len(token) > 2}
    tb = {token for token in right.split() if len(token) > 2}
    if not ta or not tb:
        return False
    inter = len(ta & tb)
    return inter / len(ta | tb) >= 0.8 and inter / min(len(ta), len(tb)) >= 0.9


def _repeats(mistake_log: list[MistakeRecord] | None, claim: str, hypothesis_id: str) -> bool:
    return _already_logged(mistake_log, claim, hypothesis_id)


def _already_logged(mistake_log: list[Any] | None, claim: str, hypothesis_id: str) -> bool:
    for item in mistake_log or []:
        prev = item.claim if hasattr(item, "claim") else str(item.get("claim", ""))
        prev_id = item.hypothesis_id if hasattr(item, "hypothesis_id") else str(item.get("hypothesis_id", ""))
        if hypothesis_id and prev_id and hypothesis_id == prev_id:
            return True
        if _same_claim(prev, claim):
            return True
    return False


def _why_from(audit: AuditReport) -> str:
    text = " ".join(f.why_it_fails.strip() for f in audit.findings if f.why_it_fails.strip())
    return _cap(text, 800) or "The independent check rejected the lead."


def _citation_texts(findings: list[AuditFinding]) -> list[str]:
    texts: list[str] = []
    for finding in findings:
        if finding.code != "unsupported_citation":
            continue
        match = re.search(r'Cited evidence is not in the dump: "(.+)"', finding.why_it_fails)
        texts.append(match.group(1) if match else finding.why_it_fails)
    return texts


def _standing_next_check(falsifier: str) -> str:
    if falsifier:
        return "The claim is not settled. It fails if: " + falsifier
    return "The claim is not settled. It fails if a dumped measurement contradicts it."


def _corrected_next_check(revised: str, falsifier: str) -> str:
    fail = f" The retracted claim fails if: {falsifier}" if falsifier else ""
    if revised and not revised.startswith(NO_STANDING_LEAD):
        short = _cap(revised, 180)
        return (
            f'Treat "{short}" as provisional and check it against the dump '
            "before calling it a lead."
            + fail
        )
    return "Do not restate the retracted claim." + fail


def _committable(claim: str | None) -> bool:
    text = (claim or "").strip()
    if not text:
        return False
    return not text.startswith(NO_STANDING_LEAD)


def _cap(text: str, limit: int = 1200) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
