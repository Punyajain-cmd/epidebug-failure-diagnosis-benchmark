"""Tests for the epistemic debugging engine and expanded schema."""

from pathlib import Path

import pytest

from epidebug.engine import EpistemicDebuggingEngine
from epidebug.schema import (
    EvaluationSplit,
    ExperimentInput,
    InformationRegime,
    TestCase,
)
from epidebug.scoring import EpiDebugScorer


ROOT = Path(__file__).parent.parent
CASES = ROOT / "test_cases"


@pytest.fixture(scope="module")
def all_cases():
    cases = TestCase.load_all(CASES)
    assert len(cases) >= 30
    return cases


def test_new_categories_and_regimes_exist():
    assert InformationRegime.INCOMPLETE.value == "incomplete"
    assert EvaluationSplit.HELD_OUT.value == "held_out"


def test_splits_applied(all_cases):
    by_id = {c.id: c for c in all_cases}
    assert by_id["RF-001"].split == EvaluationSplit.CORE
    assert by_id["RF-015"].information_regime == InformationRegime.INCOMPLETE
    assert by_id["FH-014"].information_regime == InformationRegime.AMBIGUOUS
    assert by_id["IN-016"].split == EvaluationSplit.HELD_OUT


def test_incomplete_prompt_withholds_clues(all_cases):
    case = next(c for c in all_cases if c.id == "RF-015")
    prompt = case.to_prompt()
    assert "CO2 incubator" not in prompt
    assert "withheld" in prompt.lower() or "not recorded" in prompt.lower()


def test_engine_diagnoses_buffer_case(all_cases):
    case = next(c for c in all_cases if c.id == "RF-001")
    engine = EpistemicDebuggingEngine(prefer_llm=False)
    diagnosis = engine.diagnose_case(case)
    assert diagnosis.hypotheses
    assert diagnosis.leading_cause
    assert diagnosis.recommended_intervention is not None
    assert diagnosis.uncertainty.competing_count >= 1
    blob = (diagnosis.leading_cause + " " + " ".join(diagnosis.leading_causal_chain)).lower()
    assert any(tok in blob for tok in ("ph", "buffer", "his", "ni-nta", "protonat"))
    assert any(step.lower().startswith("observed:") for step in diagnosis.leading_causal_chain)
    assert "recheck the recorded observation" in diagnosis.recommended_intervention.description.lower()
    assert case.ground_truth.root_cause not in " ".join(diagnosis.leading_causal_chain)


def test_grounding_does_not_treat_the_objective_as_an_observation(all_cases):
    case = next(c for c in all_cases if c.id == "RF-029")
    diagnosis = EpistemicDebuggingEngine(prefer_llm=False).diagnose_case(case)
    chain = " ".join(diagnosis.leading_causal_chain)
    intervention = diagnosis.recommended_intervention.description
    assert case.objective not in chain
    assert case.objective not in intervention
    assert any(step.lower().startswith("observed:") for step in diagnosis.leading_causal_chain)


def test_flange_leak_is_diagnosed_as_a_skipped_torque_sequence(all_cases):
    case = next(c for c in all_cases if c.id == "PL-009")
    diagnosis = EpistemicDebuggingEngine(prefer_llm=False).diagnose_case(case)
    lead = diagnosis.leading_cause.lower()
    assert "star" in lead or "torque sequence" in lead or "sequence" in lead
    chain = " ".join(diagnosis.leading_causal_chain)
    intervention = diagnosis.recommended_intervention.description
    assert "{'" not in chain and '{"' not in chain
    assert "{'" not in intervention and '{"' not in intervention
    assert case.objective.strip() not in chain
    assert case.objective.strip() not in intervention


def test_grounded_chains_use_observations_rather_than_objectives_or_tables(all_cases):
    engine = EpistemicDebuggingEngine(prefer_llm=False)
    for case in all_cases:
        diagnosis = engine.diagnose_case(case)
        chain = " ".join(diagnosis.leading_causal_chain)
        intervention = diagnosis.recommended_intervention.description
        assert case.objective.strip() not in chain, case.id
        assert case.objective.strip() not in intervention, case.id
        assert "{'" not in chain and '{"' not in chain, case.id
        assert "{'" not in intervention and '{"' not in intervention, case.id


def test_engine_hitl_reject_and_add_info(all_cases):
    case = next(c for c in all_cases if c.id == "IN-001")
    engine = EpistemicDebuggingEngine(prefer_llm=False)
    session = engine.open_session(case=case)
    hyp_id = session.diagnosis.hypotheses[0].id
    session = engine.reject_hypothesis(session.session_id, hyp_id, "Researcher disagrees")
    rejected = [h for h in session.diagnosis.hypotheses if h.id == hyp_id]
    assert rejected and rejected[0].status == "rejected"
    session = engine.add_information(session.session_id, "Blank reading was 0.08 AU after a dirty pedestal")
    assert "Blank reading was 0.08 AU after a dirty pedestal" in session.extra_information


def test_catalog_session_uses_attached_artifacts(all_cases, tmp_path):
    from epidebug.engine.ingest import ingest_bytes
    from epidebug.engine.session import SessionStore

    case = next(c for c in all_cases if c.id == "RF-001")
    engine = EpistemicDebuggingEngine(
        prefer_llm=False,
        sessions=SessionStore(tmp_path / "sessions"),
        cases={c.id: c for c in all_cases},
    )
    session = engine.open_session(case=case)
    csv = b"time_s,ph\n0,8.0\n1,6.4\n2,6.2\n"
    artifact = ingest_bytes("bench_ph.csv", csv, caption="Aged Tris buffer pH probe")
    session = engine.add_artifacts(session.session_id, [artifact])
    blob = " ".join(h.statement for h in session.diagnosis.hypotheses).lower()
    assert session.experiment is not None
    assert session.experiment.artifacts[0].filename == "bench_ph.csv"
    assert any(tok in blob for tok in ("ph", "buffer", "probe", "tris"))
    restored = SessionStore(tmp_path / "sessions").get(session.session_id)
    assert restored.diagnosis is not None
    assert restored.experiment.artifacts[0].filename == "bench_ph.csv"


def test_engine_freeform_experiment():
    engine = EpistemicDebuggingEngine(prefer_llm=False)
    exp = ExperimentInput(
        title="Failed Ni-NTA",
        objective="Purify His-tagged kinase; yield collapsed",
        protocol=["Used 3-week-old Tris buffer stored on the bench", "Loaded Ni-NTA column"],
        telemetry_notes=["Target in flow-through", "Elution yield 0.3 mg vs expected 5 mg"],
        contextual_clues=["CO2 incubator on the same bench"],
        domain="molecular_biology",
    )
    diagnosis = engine.diagnose_experiment(exp)
    assert diagnosis.hypotheses
    assert diagnosis.anomalies


def test_engine_scores_as_model(all_cases):
    case = next(c for c in all_cases if c.id == "RF-001")
    engine = EpistemicDebuggingEngine(prefer_llm=False)
    response = engine.diagnose_case(case).to_model_response()
    score = EpiDebugScorer().score_deterministic(case, response)
    assert 0.0 <= score.final_score <= 1.0
    assert score.epistemic.evidence_grounding is not None


@pytest.mark.parametrize(
    "case_id,category,keywords",
    [
        (
            "IN-023",
            "instrumentation_artifact",
            ("saturat", "photodiode", "clip", "rail", "detector", "tia"),
        ),
        (
            "FH-021",
            "flawed_hypothesis",
            ("near field", "friis", "inverse", "far field", "gain", "2d"),
        ),
        (
            "PL-017",
            "protocol_human_loophole",
            ("phase", "lock-in", "lock in", "quadrature", "auto-phase"),
        ),
        (
            "RF-023",
            "reagent_material_flaw",
            ("silicon", "oil", "desiccant", "contaminat", "dew"),
        ),
        (
            "IN-020",
            "instrumentation_artifact",
            ("prometheus", "counter", "reset", "scrape", "grafana"),
        ),
        (
            "RF-024",
            "reagent_material_flaw",
            ("edta", "potassium", "calcium", "tube", "contamination"),
        ),
        (
            "PL-018",
            "protocol_human_loophole",
            ("glucose", "glycolysis", "fluoride", "separat", "delay"),
        ),
        (
            "IN-025",
            "instrumentation_artifact",
            ("lipem", "ise", "sodium", "osmolality", "pseudohyponatremia"),
        ),
        (
            "FH-022",
            "flawed_hypothesis",
            ("rebound", "hammer", "core", "strength", "carbonat"),
        ),
        (
            "IN-026",
            "instrumentation_artifact",
            ("gpr", "antenna", "frequency", "tendon", "cover"),
        ),
        (
            "PL-020",
            "protocol_human_loophole",
            ("upv", "couplant", "coupling", "transducer", "velocity"),
        ),
        (
            "PL-019",
            "protocol_human_loophole",
            ("co2", "incubator", "phenol", "alkaline", "bicarbonate"),
        ),
        (
            "RF-025",
            "reagent_material_flaw",
            ("mycoplasma", "pcr", "hoechst", "glutamine", "contamination"),
        ),
        (
            "IN-027",
            "instrumentation_artifact",
            ("sampling", "trace", "span", "head"),
        ),
        (
            "PL-021",
            "protocol_human_loophole",
            ("liveness", "probe", "timeout", "restart"),
        ),
        (
            "FH-023",
            "flawed_hypothesis",
            ("stampede", "cache", "flush", "herd"),
        ),
        (
            "RF-026",
            "reagent_material_flaw",
            ("bundle", "certificate", "tls", "authority"),
        ),
        (
            "IN-029",
            "instrumentation_artifact",
            ("cmm", "stylus", "crash", "qualification"),
        ),
        (
            "RF-027",
            "reagent_material_flaw",
            ("coolant", "concentration", "refractometer", "lean"),
        ),
        (
            "PL-024",
            "protocol_human_loophole",
            ("strip", "forms", "cure", "cylinder"),
        ),
        (
            "RF-028",
            "reagent_material_flaw",
            ("alkali", "silica", "aggregate", "gel"),
        ),
        (
            "IN-032",
            "instrumentation_artifact",
            ("icteric", "jaffe", "creatinine", "bilirubin"),
        ),
        (
            "PL-026",
            "protocol_human_loophole",
            ("passage", "bank", "reporter", "culture"),
        ),
        (
            "FH-027",
            "flawed_hypothesis",
            ("accelerometer", "mount", "bearing", "vibration"),
        ),
        (
            "FH-029",
            "flawed_hypothesis",
            ("slip", "wheel", "odometry", "lidar"),
        ),
        (
            "FH-032",
            "flawed_hypothesis",
            ("hardness", "hrc", "hrb", "rockwell"),
        ),
    ],
)
def test_heuristic_covers_new_domain_cases(all_cases, case_id, category, keywords):
    case = next(c for c in all_cases if c.id == case_id)
    engine = EpistemicDebuggingEngine(prefer_llm=False)
    diagnosis = engine.diagnose_case(case)
    top = diagnosis.hypotheses[:3]
    assert top, f"{case_id} produced no hypotheses"
    blob = " ".join(
        " ".join(
            [
                h.statement,
                h.category or "",
                " ".join(h.causal_chain),
            ]
        )
        for h in top
    ).lower()
    category_hit = any(h.category == category for h in top)
    keyword_hit = any(token in blob for token in keywords)
    assert category_hit or keyword_hit, (
        f"{case_id} top hypotheses missed category {category} and keywords {keywords}: "
        + " | ".join(f"{h.id}:{h.category}" for h in top)
    )


@pytest.mark.parametrize(
    "case_id,hyp_id,needles",
    [
        ("RF-016", "tramp_oil_coolant", ("tramp", "rust", "coolant")),
        ("RF-022", "contaminated_filter_lot", ("filter", "phosphate")),
        ("RF-012", "lipf6_electrolyte_water", ("lipf6", "electrolyte", "water")),
        ("RF-021", "electrode_moisture", ("anode", "moisture")),
        ("RF-027", "lean_coolant_concentration", ("lean", "coolant", "concentration")),
        ("IN-012", "compressor_pressure_bias", ("pressure", "bias", "compressor")),
        ("IN-024", "analog_transmitter_offset", ("transmitter", "analog", "offset")),
        ("FH-003", "sn2_e2_competition", ("e2", "sn2", "elimination")),
        ("FH-014", "nonlinear_overload_damage", ("miner", "overload", "nonlinear")),
    ],
)
def test_specific_failure_modes_outrank_generic_patterns(all_cases, case_id, hyp_id, needles):
    case = next(c for c in all_cases if c.id == case_id)
    diagnosis = EpistemicDebuggingEngine(prefer_llm=False).diagnose_case(case)
    assert diagnosis.hypotheses[0].id == hyp_id
    blob = (diagnosis.leading_cause + " " + " ".join(diagnosis.leading_causal_chain)).lower()
    assert any(token in blob for token in needles)


def test_tramp_oil_recheck_does_not_cite_the_ruled_out_tool(all_cases):
    case = next(c for c in all_cases if c.id == "RF-016")
    diagnosis = EpistemicDebuggingEngine(prefer_llm=False).diagnose_case(case)
    intervention = diagnosis.recommended_intervention.description.lower()
    assert "recheck the recorded observation" in intervention
    recheck = intervention.split("recheck the recorded observation:", 1)[1]
    assert "flank wear" not in recheck
    assert any(token in recheck for token in ("ph", "rust", "tramp", "refractometer", "coolant"))


def test_every_public_case_keeps_root_cause_at_least_half(all_cases):
    engine = EpistemicDebuggingEngine(prefer_llm=False)
    scorer = EpiDebugScorer()
    for case in all_cases:
        score = scorer.score_deterministic(case, engine.diagnose_case(case).to_model_response())
        assert score.root_cause_score.score >= 0.5, case.id


def test_tools_registry():
    from epidebug.tools import TOOL_REGISTRY, get_tool, list_tools

    assert len(TOOL_REGISTRY) >= 5
    assert get_tool("ph_calculator")(solution="Tris-HCl")["calculated_ph"] == 8.0
    assert "ph_calculator" in [t["name"] for t in list_tools()]
