"""Audit model completions are charged to the request rate limit and daily budget."""

from contextlib import contextmanager

import pytest
from test_awareness import (
    THERMAL_CLAIM,
    _bad_diagnosis,
    _bad_experiment,
    _good_diagnosis,
    _good_experiment,
    _session,
)

from epidebug.engine import awareness
from epidebug.engine.budget import push_budget, reset_budget
from epidebug.engine.engine import EpistemicDebuggingEngine

ROLES = {
    awareness.AUDITOR_INSTRUCTIONS: "auditor",
    awareness.SKEPTIC_INSTRUCTIONS: "skeptic",
    awareness.PROPOSER_INSTRUCTIONS: "proposer",
    awareness.CLERK_INSTRUCTIONS: "clerk",
    awareness.CORRECTOR_INSTRUCTIONS: "corrector",
}


class FakeModel:
    available = True

    def __init__(self):
        self.calls = []
        self.before_call = None

    def complete_json(self, prompt, system, **kwargs):
        if self.before_call is not None:
            self.before_call()
        if system not in ROLES:
            return None
        self.calls.append(ROLES[system])
        if system == awareness.CORRECTOR_INSTRUCTIONS:
            return {
                "cannot_revise": False,
                "statement": "The boring process enlarged the hole beyond its target size.",
                "supporting_evidence": ["Bore measured 12.04 mm (oversize)"],
            }
        return {"cannot_object": True, "objection": ""}


@contextmanager
def budget(hook):
    token = push_budget(hook)
    try:
        yield
    finally:
        reset_budget(token)


def bad_session():
    return _session(_bad_experiment(), _bad_diagnosis(), "budget-audit")


def heuristic_baseline():
    session = bad_session()
    awareness.apply_team_audit(session)
    return session


@pytest.mark.parametrize("mode", ["team", "standalone"])
def test_every_audit_completion_is_charged_before_it_runs(mode):
    session = bad_session()
    model = FakeModel()
    charges = []
    model.before_call = lambda: charges.append("call")

    def hook():
        charges.append("charge")
        return True

    run = awareness.apply_team_audit if mode == "team" else awareness.apply_standalone_audit
    with budget(hook):
        run(session, llm=model)

    expected = (
        ["skeptic", "proposer", "clerk", "corrector", "skeptic", "proposer", "clerk"]
        if mode == "team"
        else ["auditor", "corrector", "auditor"]
    )
    assert model.calls == expected
    assert charges == ["charge", "call"] * len(expected)


@pytest.mark.parametrize("allowance", [0, 1, 2, 3, 4, 5, 6])
def test_refused_budget_stops_model_calls_for_the_rest_of_the_audit(allowance):
    session = bad_session()
    model = FakeModel()
    checks = []

    def hook():
        checks.append(1)
        # Refuse once. The audit must still stay on heuristics afterwards.
        return len(checks) <= allowance or len(checks) > allowance + 1

    with budget(hook):
        awareness.apply_team_audit(session, llm=model)

    assert len(model.calls) == allowance
    assert len(checks) == allowance + 1
    assert session.last_audit is not None
    first = session.audit_trail[0]
    assert first.triggered
    assert any(f.code == "contradiction" for f in first.findings)

    if allowance == 0:
        expected = heuristic_baseline()
        assert session.diagnosis == expected.diagnosis
        assert session.diagnosis.leading_cause == THERMAL_CLAIM
        assert [r.committed_claim for r in session.audit_trail] == [
            r.committed_claim for r in expected.audit_trail
        ]

    # The refusal does not leak into a later audit.
    later = FakeModel()
    fresh = _session(_good_experiment(), _good_diagnosis(), "later-audit")
    awareness.apply_team_audit(fresh, llm=later)
    assert later.calls


def test_offline_audit_without_a_budget_hook_uses_the_model():
    session = bad_session()
    model = FakeModel()
    awareness.apply_standalone_audit(session, llm=model)
    assert model.calls == ["auditor", "corrector", "auditor"]


def test_unavailable_model_does_not_charge_the_budget():
    checks = []
    unavailable = FakeModel()
    unavailable.available = False

    def hook():
        checks.append(1)
        return True

    with budget(hook):
        awareness.apply_team_audit(bad_session(), llm=None)
        awareness.apply_team_audit(bad_session(), llm=unavailable)
        awareness.apply_team_audit(bad_session(), llm=object())
    assert checks == []
    assert unavailable.calls == []


def test_direct_correction_checks_the_budget():
    session = bad_session()
    report = awareness.run_standalone_audit(session.diagnosis, session.experiment, session=session)
    assert report.triggered
    model = FakeModel()
    with budget(lambda: False):
        awareness.apply_correction(session, report, llm=model)
    assert model.calls == []
    assert session.diagnosis.leading_cause == THERMAL_CLAIM


def test_diagnosis_audit_remains_charged_if_it_uses_a_model(monkeypatch):
    engine = EpistemicDebuggingEngine(prefer_llm=False)
    session = engine.open_session(experiment=_bad_experiment())
    model = FakeModel()
    original = awareness.apply_standalone_audit
    calls = []

    def with_model(sess, llm=None):
        calls.append(llm)
        return original(sess, llm=model)

    monkeypatch.setattr(awareness, "apply_standalone_audit", with_model)

    session.diagnosis = _bad_diagnosis()
    session.mistake_log = []
    with budget(lambda: False):
        engine._audit_committed_lead(session)
    assert model.calls == []
    assert session.last_audit is not None

    charges = []

    def hook():
        charges.append(1)
        return True

    fresh = engine.sessions.create(experiment=_bad_experiment())
    fresh.diagnosis = _bad_diagnosis()
    with budget(hook):
        engine._audit_committed_lead(fresh)
    assert model.calls
    assert len(charges) == len(model.calls)
    # The engine itself asks for the heuristic audit during diagnosis.
    assert calls == [None, None]


@pytest.fixture
def api_factory(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from web import security
    from web.app import create_app

    def make(**limits):
        env = {
            "EPIDEBUG_RATE_PER_MIN": "100",
            "EPIDEBUG_RATE_PER_HOUR": "100",
            "EPIDEBUG_DAILY_LLM_CAP": "100",
            "EPIDEBUG_RATE_BACKEND": "memory",
        }
        env.update({k: str(v) for k, v in limits.items()})
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        app = create_app(upload_dir=tmp_path, prefer_llm=False, cases=[])
        client = TestClient(app)
        created = client.post(
            "/api/diagnose",
            json={"experiment": _bad_experiment().model_dump(mode="json")},
        )
        assert created.status_code == 200, created.text
        sid = created.json()["session_id"]
        engine = app.state.engine
        session = engine.sessions.get(sid)
        session.experiment = _bad_experiment()
        session.diagnosis = _bad_diagnosis()
        session.mistake_log = []
        session.rejected = {}
        session.audit_trail = []
        engine.sessions.save(session)

        model = FakeModel()
        engine.llm = model
        engine.prefer_llm = True

        hits = {"llm": 0, "budget": 0}
        original_hit = security.MemoryBackend.hit

        def tracked(self, key, limits_):
            allowed = original_hit(self, key, limits_)
            prefix = key.split(":", 1)[0]
            if allowed and prefix in hits:
                hits[prefix] += 1
            return allowed

        monkeypatch.setattr(security.MemoryBackend, "hit", tracked)
        return client, sid, model, hits

    return make


def test_audit_endpoint_charges_each_completion(api_factory):
    client, sid, model, hits = api_factory()
    observed = []
    model.before_call = lambda: observed.append(dict(hits))

    res = client.post(f"/api/sessions/{sid}/audit")
    assert res.status_code == 200, res.text
    assert model.calls == [
        "skeptic", "proposer", "clerk", "corrector", "skeptic", "proposer", "clerk",
    ]
    # One initial hit for the request, then one hit per internal completion.
    assert observed == [{"llm": i + 2, "budget": i + 2} for i in range(len(model.calls))]
    assert hits == {"llm": 8, "budget": 8}


@pytest.mark.parametrize(
    "limit, blocked_status",
    [
        ("EPIDEBUG_RATE_PER_MIN", 429),
        ("EPIDEBUG_RATE_PER_HOUR", 429),
        ("EPIDEBUG_DAILY_LLM_CAP", 503),
    ],
)
@pytest.mark.parametrize("allowance", [0, 3])
def test_audit_endpoint_falls_back_to_heuristics(api_factory, limit, blocked_status, allowance):
    # The diagnosis request consumes one hit, and the audit request consumes another.
    client, sid, model, hits = api_factory(**{limit: 2 + allowance})

    res = client.post(f"/api/sessions/{sid}/audit")
    assert res.status_code == 200, res.text
    assert len(model.calls) == allowance

    saved = client.app.state.engine.sessions.get(sid)
    assert saved.last_audit is not None
    assert saved.last_audit.mode == "team"
    expected = heuristic_baseline()
    assert saved.diagnosis.leading_cause == expected.diagnosis.leading_cause == THERMAL_CLAIM
    assert [f.code for f in saved.audit_trail[0].findings] == [
        f.code for f in expected.audit_trail[0].findings
    ]

    again = client.post(f"/api/sessions/{sid}/audit")
    assert again.status_code == blocked_status
    assert len(model.calls) == allowance


def test_heuristic_web_audit_does_not_add_internal_charges(api_factory):
    client, sid, model, hits = api_factory()
    client.app.state.engine.prefer_llm = False
    res = client.post(f"/api/sessions/{sid}/audit")
    assert res.status_code == 200, res.text
    assert model.calls == []
    assert hits == {"llm": 1, "budget": 1}


def test_failed_model_call_is_charged_and_falls_back(api_factory):
    client, sid, model, hits = api_factory()

    def fail():
        raise RuntimeError("model unavailable")

    model.before_call = fail
    res = client.post(f"/api/sessions/{sid}/audit")
    assert res.status_code == 200, res.text
    # Three initial roles and one corrector, then three roles for the replacement.
    assert hits == {"llm": 8, "budget": 8}
    saved = client.app.state.engine.sessions.get(sid)
    assert saved.diagnosis.leading_cause == THERMAL_CLAIM
