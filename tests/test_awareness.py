"""External mistake-awareness loop.

The bad fixture is a worn-insert story that the dump contradicts:
the bore is oversize, the insert is new, and the cited 0.42 mm flank
wear is not in the dump. The good fixture cites lines that are in the dump.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from epidebug.engine.awareness import (
    apply_standalone_audit,
    apply_team_audit,
    run_team_audit,
)
from epidebug.engine.engine import EpistemicDebuggingEngine
from epidebug.engine.session import DiagnosisSession, FollowUpRecord
from epidebug.schema import (
    Anomaly,
    Diagnosis,
    EvidenceItem,
    ExperimentInput,
    Hypothesis,
    InterventionPlan,
    UncertaintyReport,
)


WORN_CLAIM = "A worn carbide insert rubbed and left the bore undersize."
THERMAL_CLAIM = "Spindle thermal growth left the bore oversize."
WET_CLAIM = (
    "Residual water in the opened electrolyte hydrolyzed the cell during "
    "2C charge and the pack vented."
)
FAKE_CITATION = "Flank wear measured 0.42 mm on insert T7 after 400 parts"


def _bad_experiment() -> ExperimentInput:
    return ExperimentInput(
        title="Bore check",
        objective="Finish a 12.00 mm bore",
        unexpected_outcome=(
            "Bore measured 12.04 mm (oversize). The carbide insert was new."
        ),
        materials=["New carbide insert"],
        telemetry_notes=[
            "Insert flank wear 0.01 mm, within spec",
            "No spindle overload alarm",
        ],
        setup_description="Fresh insert installed at the start of the lot.",
    )


def _bad_diagnosis() -> Diagnosis:
    return Diagnosis(
        title="Bore check",
        leading_cause=WORN_CLAIM,
        leading_causal_chain=[
            "Insert flank wear reached 0.42 mm",
            "Rubbing deflected the cutter",
            "The bore came out undersize",
        ],
        hypotheses=[
            Hypothesis(
                id="tool_wear",
                statement=WORN_CLAIM,
                score=0.93,
                posterior=0.91,
                supporting_evidence=[EvidenceItem(statement=FAKE_CITATION)],
                causal_chain=[
                    "Insert flank wear reached 0.42 mm",
                    "Rubbing deflected the cutter",
                    "The bore came out undersize",
                ],
            ),
            Hypothesis(
                id="thermal_growth",
                statement=THERMAL_CLAIM,
                score=0.22,
                posterior=0.09,
                supporting_evidence=[
                    EvidenceItem(statement="Bore measured 12.04 mm (oversize)"),
                ],
                causal_chain=[
                    "Spindle warmed during the cut",
                    "The bore came out oversize",
                ],
            ),
        ],
        uncertainty=UncertaintyReport(confidence=0.91, competing_count=2),
        anomalies=[
            Anomaly(
                name="stated_failure",
                description=(
                    "Bore measured 12.04 mm (oversize). The carbide insert was new."
                ),
                severity=0.8,
                source="objective",
            )
        ],
        recommended_intervention=InterventionPlan(
            description="Measure insert flank wear and compare the bore to 12.00 mm.",
            target_hypothesis_id="tool_wear",
            predicted_if_true="Flank wear is high and the bore is undersize.",
            predicted_if_false="Flank wear is within spec and the bore is not undersize.",
        ),
    )


def _good_experiment() -> ExperimentInput:
    return ExperimentInput(
        title="Pack vent",
        objective="Charge a 6S2P pack at 2C without venting",
        unexpected_outcome=(
            "Cells vented and the pack temperature reached 94 C on a 2C charge."
        ),
        materials=["Opened LiPF6 electrolyte bottle"],
        processing=["Cells filled in ambient air then crimped"],
        telemetry_notes=[
            "Pack temperature rose from 25 C to 94 C",
            "Charger log: ERROR overheat pack_main",
        ],
        contextual_clues=["Electrolyte bottle had been opened the previous shift"],
    )


def _good_diagnosis() -> Diagnosis:
    chain = [
        "Opened electrolyte bottle admitted ambient moisture",
        "Water in the electrolyte heated the cell during 2C charge",
        "Cells vented and the pack temperature reached 94 C",
    ]
    return Diagnosis(
        title="Pack vent",
        leading_cause=WET_CLAIM,
        leading_causal_chain=chain,
        hypotheses=[
            Hypothesis(
                id="wet_electrolyte",
                statement=WET_CLAIM,
                score=0.62,
                posterior=0.55,
                supporting_evidence=[
                    EvidenceItem(statement="Opened LiPF6 electrolyte bottle"),
                    EvidenceItem(statement="Cells filled in ambient air then crimped"),
                    EvidenceItem(statement="Pack temperature rose from 25 C to 94 C"),
                ],
                causal_chain=chain,
            ),
            Hypothesis(
                id="charger_setpoint",
                statement="The charger setpoint was above the cell limit.",
                score=0.3,
                posterior=0.3,
                supporting_evidence=[
                    EvidenceItem(statement="Charger log: ERROR overheat pack_main"),
                ],
                causal_chain=[
                    "Charger allowed current past the cell limit",
                    "Pack overheated",
                ],
            ),
        ],
        uncertainty=UncertaintyReport(
            confidence=0.55,
            competing_count=2,
            missing_information=["Karl Fischer water titer"],
        ),
        anomalies=[
            Anomaly(
                name="stated_failure",
                description=(
                    "Cells vented and the pack temperature reached 94 C on a 2C charge."
                ),
                severity=0.8,
                source="objective",
            ),
            Anomaly(
                name="observation_1",
                description="Pack temperature rose from 25 C to 94 C",
                severity=0.65,
                source="telemetry",
            ),
        ],
        recommended_intervention=InterventionPlan(
            description="Karl Fischer the electrolyte and rerun the 2C charge on a dry lot.",
            target_hypothesis_id="wet_electrolyte",
            predicted_if_true="Water is high and a dry lot does not vent.",
            predicted_if_false="A dry electrolyte lot still vents at the same charge rate.",
        ),
    )


def _session(experiment: ExperimentInput, diagnosis: Diagnosis, session_id: str) -> DiagnosisSession:
    return DiagnosisSession(
        session_id=session_id,
        created_at="2026-01-01T00:00:00+00:00",
        title=experiment.title,
        experiment=experiment,
        diagnosis=diagnosis,
    )


def test_contradicting_lead_is_corrected_and_kept_visible():
    session = _session(_bad_experiment(), _bad_diagnosis(), "bad-bore")
    apply_standalone_audit(session)

    audit = next(item for item in session.audit_trail if item.committed_claim == WORN_CLAIM)
    assert audit.mechanism == "external_epistemic_loop"
    assert audit.external_check is True
    assert audit.mode == "standalone"
    assert audit.triggered is True
    assert audit.settled is False
    assert audit.correction_state == "corrected"
    assert audit.confidence_before == pytest.approx(0.91)
    assert "undersize" in audit.falsifier.lower() or "flank" in audit.falsifier.lower()
    codes = {finding.code for finding in audit.findings}
    assert "contradiction" in codes
    assert "unsupported_citation" in codes
    assert "chain_gap" in codes
    assert any(role.role == "auditor" for role in audit.roles)

    final = session.last_audit
    assert final is not None
    assert final.committed_claim == THERMAL_CLAIM
    assert final.triggered is False
    assert final.claim_standing is True
    assert final.settled is False
    assert final.passes_run == 2
    assert WORN_CLAIM in final.prior_retractions
    assert session.correction_state == "standing"
    assert len(session.mistake_log) == 1
    mistake = session.mistake_log[0]
    assert mistake.claim == WORN_CLAIM
    assert mistake.confidence_before == pytest.approx(0.91)
    assert "0.42" in mistake.why_it_fails
    assert "oversize" in mistake.why_it_fails
    assert mistake.next_check

    failed = next(h for h in session.diagnosis.hypotheses if h.id == "tool_wear")
    assert failed.status == "rejected"
    assert failed.rejected_reason.startswith("rejected-by-self")
    assert "undersize" in failed.statement
    assert session.rejected["tool_wear"].startswith("rejected-by-self")
    assert session.diagnosis.leading_cause == THERMAL_CLAIM
    assert "undersize" not in session.diagnosis.leading_cause


def test_team_cannot_close_while_clerk_flags_a_fake_citation():
    session = _session(_bad_experiment(), _bad_diagnosis(), "bad-team")
    apply_team_audit(session)
    audit = next(item for item in session.audit_trail if item.committed_claim == WORN_CLAIM)
    assert audit.mode == "team"
    assert audit.triggered is True
    assert audit.team_closed is False
    assert audit.settled is False
    assert session.last_audit.committed_claim == THERMAL_CLAIM
    assert session.last_audit.triggered is False
    assert session.last_audit.team_closed is True
    assert WORN_CLAIM in session.last_audit.prior_retractions
    roles = {role.role: role for role in audit.roles}
    assert set(roles) == {"proposer", "skeptic", "evidence_clerk"}
    assert roles["skeptic"].instructions != roles["evidence_clerk"].instructions
    assert "silence is not agreement" in roles["skeptic"].instructions.lower()
    assert "no unresolved objection" not in roles["skeptic"].content.lower()
    assert "unresolved objection" in roles["skeptic"].content.lower()
    assert roles["evidence_clerk"].unsupported_citations
    assert FAKE_CITATION[:40] in roles["evidence_clerk"].content
    assert session.diagnosis.leading_cause == THERMAL_CLAIM
    assert session.mistake_log[0].source == "team"


def test_well_supported_lead_stands_with_explicit_skeptic():
    session = _session(_good_experiment(), _good_diagnosis(), "good-pack")
    before = session.diagnosis.leading_cause
    apply_team_audit(session)
    audit = session.last_audit
    assert audit.triggered is False
    assert audit.team_closed is True
    assert audit.claim_standing is True
    assert audit.settled is False
    assert audit.dump_checked is True
    assert "dry electrolyte" in audit.falsifier
    assert session.mistake_log == []
    assert session.diagnosis.leading_cause == before
    assert session.correction_state == "standing"
    skeptic = next(role for role in audit.roles if role.role == "skeptic")
    clerk = next(role for role in audit.roles if role.role == "evidence_clerk")
    assert "no unresolved objection" in skeptic.content.lower()
    assert clerk.unsupported_citations == []
    assert "no unsupported citation" in clerk.content.lower()


def test_repeated_claim_is_not_logged_twice():
    session = _session(_bad_experiment(), _bad_diagnosis(), "repeat")
    apply_standalone_audit(session)
    assert len(session.mistake_log) == 1
    first = session.mistake_log[0].claim

    revived = _bad_diagnosis()
    revived.hypotheses[0].id = "tool_wear_again"
    session.diagnosis = revived
    apply_standalone_audit(session)

    assert len(session.mistake_log) == 1
    assert session.mistake_log[0].claim == first
    repeat_pass = next(
        item for item in session.audit_trail if any(f.code == "repeat_mistake" for f in item.findings)
    )
    assert repeat_pass.triggered is True
    again = next(h for h in session.diagnosis.hypotheses if h.id == "tool_wear_again")
    assert again.status == "rejected"
    assert again.rejected_reason.startswith("rejected-by-self")
    assert session.diagnosis.leading_cause != WORN_CLAIM
    kept = next(h for h in session.diagnosis.hypotheses if h.id == "tool_wear")
    assert kept.status == "rejected"


def test_llm_cannot_veto_a_heuristic_attack():
    class Quiet:
        available = True

        def complete_json(self, prompt, system):
            return {"cannot_object": True, "objection": ""}

    session = _session(_bad_experiment(), _bad_diagnosis(), "quiet-llm")
    apply_standalone_audit(session, llm=Quiet())
    assert any(item.triggered for item in session.audit_trail)
    assert session.mistake_log
    assert session.diagnosis.hypotheses[0].id != "tool_wear" or (
        session.diagnosis.hypotheses[0].status == "rejected"
    )
    failed = next(h for h in session.diagnosis.hypotheses if h.id == "tool_wear")
    assert failed.status == "rejected"


def test_llm_objection_is_disagreement_not_a_vote():
    class Attacker:
        available = True

        def complete_json(self, prompt, system):
            return {
                "cannot_object": False,
                "objection": (
                    "The chain never shows that residual water, rather than "
                    "the charger limit, produced the vent."
                ),
            }

    session = _session(_good_experiment(), _good_diagnosis(), "attacker")
    apply_team_audit(session, llm=Attacker())
    assert session.last_audit.triggered is True
    assert session.last_audit.team_closed is False
    assert any(f.code == "llm_objection" for f in session.last_audit.findings)
    failed = next(h for h in session.diagnosis.hypotheses if h.id == "wet_electrolyte")
    assert failed.status == "rejected"
    assert failed.rejected_reason.startswith("rejected-by-self")
    assert session.mistake_log[0].claim == WET_CLAIM


def test_team_roles_are_separate_contexts():
    report = run_team_audit(_good_diagnosis(), _good_experiment())
    roles = {role.role: role for role in report.roles}
    assert set(roles) == {"proposer", "skeptic", "evidence_clerk"}
    prompts = {role.instructions for role in report.roles}
    assert len(prompts) == 3
    assert "Committed lead" in roles["proposer"].content
    assert roles["proposer"].content != roles["skeptic"].content


def test_heuristic_engine_prefers_thermal_growth_when_the_insert_is_new():
    engine = EpistemicDebuggingEngine(prefer_llm=False)
    experiment = ExperimentInput(
        title="Finish bore",
        domain="manufacturing",
        unexpected_outcome="The bore came out oversize after the spindle warmed.",
        materials=["New carbide insert"],
        telemetry_notes=[
            "Spindle temperature rose during the cut",
            "Thermal growth moved the tool",
            "Insert was new",
        ],
        setup_description="No warm-up dwell before the finish pass.",
    )
    session = engine.open_session(experiment=experiment)
    lead = (session.diagnosis.leading_cause or "").lower()
    assert "thermal" in lead
    assert session.last_audit is not None
    assert session.last_audit.settled is False


def test_dump_already_matching_the_falsifier_retracts_without_a_person():
    """The record itself is the disconfirming result. Nobody has to say so."""
    claim = "The Grignard failed because the substrate was impure, not because the solvent was wet."
    experiment = ExperimentInput(
        title="Grignard quench",
        unexpected_outcome="Conversion collapsed and hydrolysis byproducts appeared.",
        materials=["THF lot opened last week"],
        telemetry_notes=[
            "Karl Fischer water is high",
            "A dry solvent lot restores conversion",
        ],
    )
    diagnosis = Diagnosis(
        title="Grignard quench",
        leading_cause=claim,
        hypotheses=[
            Hypothesis(
                id="impure_substrate",
                statement=claim,
                score=0.7,
                posterior=0.7,
                supporting_evidence=[
                    EvidenceItem(statement="Conversion collapsed and hydrolysis byproducts appeared"),
                ],
            ),
            Hypothesis(
                id="wet_solvent",
                statement="Moisture-contaminated solvent quenched the Grignard.",
                score=0.4,
                posterior=0.3,
                supporting_evidence=[
                    EvidenceItem(statement="Karl Fischer water is high"),
                ],
            ),
        ],
        uncertainty=UncertaintyReport(confidence=0.7, competing_count=2),
        recommended_intervention=InterventionPlan(
            description="Karl Fischer the solvent and rerun on a dry lot.",
            target_hypothesis_id="impure_substrate",
            predicted_if_true="Karl Fischer water is below 20 ppm and a dry rerun still fails.",
            predicted_if_false="Karl Fischer water is high and a dry solvent lot restores conversion.",
        ),
    )
    session = _session(experiment, diagnosis, "already")
    apply_standalone_audit(session)
    caught = next(item for item in session.audit_trail if item.hypothesis_id == "impure_substrate")
    assert any(finding.code == "already_falsified" for finding in caught.findings)
    failed = next(h for h in session.diagnosis.hypotheses if h.id == "impure_substrate")
    assert failed.status == "rejected"
    assert failed.rejected_reason.startswith("rejected-by-self")
    assert session.diagnosis.leading_cause != claim
    assert session.followups == []


def test_protocol_plan_does_not_count_as_an_observed_falsifier():
    """Naming the planned check is not the same as recording its result."""
    claim = "Rebound-hammer readings were treated as compressive strength without a mix-specific correlation or core calibration."
    session = DiagnosisSession(
        session_id="catalog-plan",
        created_at="2026-01-01T00:00:00+00:00",
        title="Rebound deck",
        case_id="FH-022",
        case_record=(
            "Decide whether a 28-day parking-deck pour meets the specified 32 MPa "
            "compressive strength using field rebound readings, then confirm with cores "
            "if the deck is to open.\n"
            "Soffit rebound converts to 22.4 MPa on the generic curve.\n"
            "All three cores exceed 32 MPa."
        ),
        observed_record=(
            "Soffit rebound converts to 22.4 MPa on the generic curve.\n"
            "All three cores exceed 32 MPa."
        ),
        diagnosis=Diagnosis(
            title="Rebound deck",
            leading_cause=claim,
            hypotheses=[
                Hypothesis(id="rebound_hammer_uncalibrated", statement=claim, score=0.7, posterior=0.7),
                Hypothesis(
                    id="mix_water_chloride",
                    statement="Chloride-bearing mix water pushed concrete chloride over the limit.",
                    score=0.3,
                    posterior=0.3,
                ),
            ],
            uncertainty=UncertaintyReport(confidence=0.7, competing_count=2),
            recommended_intervention=InterventionPlan(
                description="Cut cores and compare them with the rebound conversion.",
                target_hypothesis_id="rebound_hammer_uncalibrated",
                predicted_if_true="Cores disagree with the generic rebound conversion.",
                predicted_if_false="Cores confirm the rebound-based strength.",
            ),
        ),
    )
    apply_standalone_audit(session)
    assert session.diagnosis.leading_cause == claim
    assert not any(
        finding.code == "already_falsified"
        for audit in session.audit_trail
        for finding in audit.findings
    )


def test_catalog_session_keeps_the_rebound_lead():
    from pathlib import Path

    from epidebug.schema import TestCase

    case = TestCase.from_yaml(
        Path(__file__).resolve().parents[1]
        / "test_cases"
        / "flawed_hypothesis"
        / "FH-022_rebound_hammer_as_strength.yaml"
    )
    engine = EpistemicDebuggingEngine(prefer_llm=False)
    session = engine.open_session(case=case)
    assert "rebound" in (session.diagnosis.leading_cause or "").lower()
    assert session.observed_record
    assert "confirm with cores" not in session.observed_record.lower()


def test_partial_observation_overlap_does_not_retract_catalog_leads():
    from pathlib import Path

    from epidebug.schema import TestCase

    engine = EpistemicDebuggingEngine(prefer_llm=False)
    cases = {case.id: case for case in TestCase.load_all(Path(__file__).resolve().parents[1] / "test_cases")}
    near_field = engine.open_session(case=cases["FH-021"])
    assert "near field" in (near_field.diagnosis.leading_cause or "").lower() or "inverse-square" in (near_field.diagnosis.leading_cause or "").lower() or "friis" in (near_field.diagnosis.leading_cause or "").lower()
    mycoplasma = engine.open_session(case=cases["RF-025"])
    assert "mycoplasma" in (mycoplasma.diagnosis.leading_cause or "").lower()


def test_model_replacement_is_kept_only_when_the_dump_supports_it():
    class Corrector:
        available = True

        def complete_json(self, prompt, system):
            if "cannot_revise" in prompt or "correcting your own previous lead" in system:
                return {
                    "cannot_revise": False,
                    "statement": "Moisture in the opened THF lot quenched the Grignard.",
                    "causal_chain": ["Water protonated the reagent", "Conversion collapsed"],
                    "supporting_evidence": ["Karl Fischer water is high"],
                }
            return {"cannot_object": True, "objection": ""}

    claim = "The Grignard failed because the substrate was impure, not because the solvent was wet."
    experiment = ExperimentInput(
        title="Grignard quench",
        unexpected_outcome="Conversion collapsed.",
        telemetry_notes=["Karl Fischer water is high", "A dry solvent lot restores conversion"],
    )
    diagnosis = Diagnosis(
        title="Grignard quench",
        leading_cause=claim,
        hypotheses=[
            Hypothesis(id="impure_substrate", statement=claim, score=0.8, posterior=0.8),
        ],
        uncertainty=UncertaintyReport(confidence=0.8, competing_count=1),
        recommended_intervention=InterventionPlan(
            description="Karl Fischer the solvent.",
            target_hypothesis_id="impure_substrate",
            predicted_if_true="Karl Fischer water is below 20 ppm and a dry rerun still fails.",
            predicted_if_false="Karl Fischer water is high and a dry solvent lot restores conversion.",
        ),
    )
    session = _session(experiment, diagnosis, "model-fix")
    apply_standalone_audit(session, llm=Corrector())
    assert session.mistake_log[0].claim == claim
    replacement = next(h for h in session.diagnosis.hypotheses if h.id == "self_correction")
    assert replacement.status == "active"
    assert "Karl Fischer" in replacement.supporting_evidence[0].statement
    assert session.diagnosis.leading_cause == replacement.statement
    assert session.last_audit.committed_claim == replacement.statement
    assert session.last_audit.triggered is False
    assert session.last_audit.settled is False
    assert claim in session.last_audit.prior_retractions


def test_model_replacement_is_dropped_when_it_invents_a_citation():
    class Inventor:
        available = True

        def complete_json(self, prompt, system):
            return {
                "cannot_revise": False,
                "statement": "A hidden catalyst poison at 900 ppm stopped the reaction.",
                "supporting_evidence": ["ICP poison assay read 900 ppm"],
            }

    session = _session(_bad_experiment(), _bad_diagnosis(), "invented")
    apply_standalone_audit(session, llm=Inventor())
    assert all(h.id != "self_correction" for h in session.diagnosis.hypotheses)
    assert session.diagnosis.leading_cause == THERMAL_CLAIM


def test_followup_matching_the_falsifier_retracts_without_a_reviewer():
    session = _session(_good_experiment(), _good_diagnosis(), "falsifier")
    session.followups.append(
        FollowUpRecord(
            intervention="Karl Fischer the electrolyte and rerun the 2C charge on a dry lot.",
            outcome="A dry electrolyte lot still vents at the same charge rate.",
            timestamp="2026-01-02T00:00:00+00:00",
        )
    )
    apply_standalone_audit(session)
    caught = next(item for item in session.audit_trail if item.hypothesis_id == "wet_electrolyte")
    assert caught.triggered is True
    assert any(finding.code == "falsifier_hit" for finding in caught.findings)
    failed = next(h for h in session.diagnosis.hypotheses if h.id == "wet_electrolyte")
    assert failed.status == "rejected"
    assert failed.rejected_reason.startswith("rejected-by-self")
    assert session.mistake_log[0].claim == WET_CLAIM
    assert "falsifier" in session.mistake_log[0].why_it_fails.lower()
    assert session.diagnosis.leading_cause != WET_CLAIM
    assert session.last_audit.settled is False


def test_dump_denial_of_the_lead_mechanism_is_a_self_caught_mistake():
    claim = "Flank wear on the insert left the finish cut out of tolerance."
    experiment = ExperimentInput(
        title="Finish cut",
        unexpected_outcome="The finish cut drifted out of tolerance.",
        telemetry_notes=["Insert flank wear 0.01 mm, within spec"],
    )
    diagnosis = Diagnosis(
        title="Finish cut",
        leading_cause=claim,
        hypotheses=[
            Hypothesis(
                id="wear",
                statement=claim,
                score=0.8,
                posterior=0.8,
                supporting_evidence=[EvidenceItem(statement="The finish cut drifted out of tolerance")],
                contradictory_evidence=[
                    EvidenceItem(statement="Insert flank wear 0.01 mm, within spec"),
                ],
                causal_chain=["Flank wear changed the cutter", "The finish cut drifted"],
            ),
            Hypothesis(
                id="fixture",
                statement="The fixture shifted during the finish cut.",
                score=0.3,
                posterior=0.2,
                supporting_evidence=[EvidenceItem(statement="The finish cut drifted out of tolerance")],
            ),
        ],
        uncertainty=UncertaintyReport(confidence=0.8, competing_count=2),
    )
    session = _session(experiment, diagnosis, "denial")
    apply_standalone_audit(session)
    caught = next(item for item in session.audit_trail if item.hypothesis_id == "wear")
    assert any(finding.code == "ignored_contradiction" for finding in caught.findings)
    failed = next(h for h in session.diagnosis.hypotheses if h.id == "wear")
    assert failed.status == "rejected"
    assert failed.rejected_reason.startswith("rejected-by-self")
    assert session.diagnosis.leading_cause != claim


def test_unrelated_denial_does_not_retract_a_different_mechanism():
    session = _session(_good_experiment(), _good_diagnosis(), "unrelated")
    lead = session.diagnosis.hypotheses[0]
    lead.contradictory_evidence = [
        EvidenceItem(statement="Insert flank wear 0.01 mm, within spec"),
    ]
    session.experiment.telemetry_notes.append("Insert flank wear 0.01 mm, within spec")
    apply_team_audit(session)
    assert session.diagnosis.leading_cause == WET_CLAIM
    assert session.last_audit.triggered is False
    assert session.mistake_log == []


def test_catalog_case_record_is_checked_without_the_answer():
    record = (
        "Objective: finish the bore to 12.00 mm\n"
        "Bore measured 12.04 mm (oversize). Insert was new."
    )
    session = DiagnosisSession(
        session_id="catalog",
        created_at="2026-01-01T00:00:00+00:00",
        title="Catalog bore",
        case_id="MFG-FAKE",
        case_record=record,
        diagnosis=_bad_diagnosis(),
    )
    apply_standalone_audit(session)
    caught = next(item for item in session.audit_trail if item.committed_claim == WORN_CLAIM)
    assert caught.dump_checked is True
    codes = {finding.code for finding in caught.findings}
    assert "contradiction" in codes or "unsupported_citation" in codes
    assert session.diagnosis.leading_cause != WORN_CLAIM
    source = Path(__file__).resolve().parents[1] / "epidebug" / "engine" / "awareness.py"
    text = source.read_text(encoding="utf-8")
    assert "ground_truth" not in text


def test_audit_module_does_not_read_benchmark_labels():
    import epidebug.engine.awareness as awareness

    source = Path(awareness.__file__).read_text(encoding="utf-8")
    assert "ground_truth" not in source
    assert "GroundTruth" not in source
    tree = ast.parse(source)
    modules: list[str] = []
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.append(node.module)
            names.extend(alias.name for alias in node.names)
    joined = " ".join(modules + names)
    assert "scoring" not in joined
    assert "GroundTruth" not in names


def test_open_session_runs_standalone_audit_without_a_key():
    engine = EpistemicDebuggingEngine(prefer_llm=False)
    experiment = ExperimentInput(
        title="Pack",
        unexpected_outcome="Cells vented at 94 C",
        materials=["Opened LiPF6 bottle"],
        processing=["Filled in air"],
    )
    session = engine.open_session(experiment=experiment)
    assert session.last_audit is not None
    assert session.last_audit.mode == "standalone"
    assert session.last_audit.mechanism == "external_epistemic_loop"
    assert session.last_audit.settled is False
    assert session.last_audit.falsifier
    assert session.last_audit.external_check is True


@pytest.fixture
def api(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from web.app import create_app

    app = create_app(upload_dir=tmp_path, prefer_llm=False, cases=[])
    return TestClient(app)


def test_diagnose_runs_audit_and_team_endpoint_corrects(api):
    experiment = ExperimentInput(
        title="Pack",
        unexpected_outcome="Cells vented on 2C charge",
        materials=["Opened LiPF6 bottle"],
    )
    created = api.post("/api/diagnose", json={"experiment": experiment.model_dump(mode="json")})
    assert created.status_code == 200
    body = created.json()
    assert body["view"]["contract_version"] == "0.6"
    assert body["view"]["self_audit"]["ran"] is True
    assert body["view"]["self_audit"]["mechanism"] == "external_epistemic_loop"
    assert body["view"]["self_audit"]["settled"] is False
    assert body["view"]["self_audit"]["mode"] == "standalone"
    assert body["last_audit"]["external_check"] is True

    session_id = body["session_id"]
    engine = api.app.state.engine
    session = engine.sessions.get(session_id)
    session.experiment = _bad_experiment()
    session.diagnosis = _bad_diagnosis()
    engine.sessions.save(session)

    audited = api.post(f"/api/sessions/{session_id}/audit")
    assert audited.status_code == 200
    corrected = audited.json()
    assert corrected["view"]["contract_version"] == "0.6"
    assert corrected["view"]["self_audit"]["mode"] == "team"
    assert corrected["view"]["self_audit"]["settled"] is False
    assert WORN_CLAIM in corrected["view"]["self_audit"]["prior_retractions"]
    assert corrected["view"]["self_audit"]["passes_run"] == 2
    assert corrected["mistake_log"]
    assert any("0.42" in row["why_it_fails"] for row in corrected["mistake_log"])
    failed = next(
        h for h in corrected["diagnosis"]["hypotheses"] if h["id"] == "tool_wear"
    )
    assert failed["status"] == "rejected"
    assert failed["rejected_reason"].startswith("rejected-by-self")
    assert corrected["diagnosis"]["leading_cause"] == THERMAL_CLAIM

    missing = api.post("/api/sessions/missing-session/audit")
    assert missing.status_code == 404

    page = api.get("/")
    assert page.status_code == 200
    assert b"Self-audit" in page.content
    assert b"auditCard" in page.content
    script = api.get("/assets/app.js")
    assert b"teamAuditBtn" in script.content
    assert b"/audit" in script.content
