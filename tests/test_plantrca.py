"""Offline tests: simulator, twin, tools, baselines, and the agent loop against a fake client."""

from types import SimpleNamespace

import numpy as np
import pytest

from plantrca import agent, llm
from plantrca.baselines import rules_rank
from plantrca.dataset import normal_year, twin
from plantrca.dataset import test_set as _test_set
from plantrca.station import IDX, STATES, TAGS, WINDOW, Fault, setpoint_for, simulate
from plantrca.tools import EVIDENCE_TOOLS, SUBMIT, Toolbox


@pytest.fixture(scope="module")
def tw():
    return twin()


def test_simulator_is_deterministic():
    a = simulate(1000, np.random.default_rng(3), Fault("cavitation", 0.5))
    b = simulate(1000, np.random.default_rng(3), Fault("cavitation", 0.5))
    assert a.shape == (WINDOW, len(TAGS))
    assert np.array_equal(a, b)


def test_normal_matches_plant_debate_operating_point():
    w = simulate(300 * 1440 + 4 * 60, np.random.default_rng(0))  # November, 04:00, 1200 gpm
    assert setpoint_for(300 * 1440) == 1200
    assert abs(w[:, IDX["PT-101"]].mean() - 85) < 2
    assert abs(w[:, IDX["PT-100"]].mean() - 22) < 1
    assert abs(w[:, IDX["JT-101"]].mean() - 48) < 1


def test_drift_moves_only_pt101():
    rng_a, rng_b = np.random.default_rng(5), np.random.default_rng(5)
    n = simulate(200 * 1440 + 13 * 60, rng_a)
    d = simulate(200 * 1440 + 13 * 60, rng_b, Fault("pt101_drift", 1.0))
    moved = [t for t in TAGS if abs(n[:, IDX[t]].mean() - d[:, IDX[t]].mean()) > 1e-9]
    assert moved == ["PT-101"]


def test_fcv_stays_in_range_at_full_severity():
    rng = np.random.default_rng(9)
    for st in STATES:
        if st == "cavitation":  # cavitation bursts may briefly saturate the valve, as hunting does
            continue
        w = simulate(300 * 1440 + 13 * 60, rng, Fault(st, 1.0))
        assert w[:, IDX["FCV-101"]].mean() < 95, st


def test_twin_thresholds_are_out_of_sample(tw):
    w, sp, calib = normal_year()
    assert 0.2 < calib.mean() < 0.3
    assert set(tw.regimes) == {1100.0, 1200.0}
    # On held-out normal windows, about 1% exceed each physics threshold by construction
    exceed = np.mean([[r["score"] > 1 for r in tw.physics(x)] for x in w[calib][::10]])
    assert exceed < 0.05


def test_tools_render_and_schemas_are_strict(tw):
    c = _test_set()[20]
    box = Toolbox(tw, c.window, c.setpoint)
    for name in EVIDENCE_TOOLS:
        out = box.call(name, {"tags": []})
        assert out.startswith("### ")
    for t in list(EVIDENCE_TOOLS.values()) + [SUBMIT]:
        s = t["input_schema"]
        assert t["strict"] and s["additionalProperties"] is False and set(s["required"]) == set(s["properties"])


def test_unknown_setpoint_warns(tw):
    c = _test_set()[0]
    box = Toolbox(tw, c.window, 900.0)
    assert "[WARNING]" in box.get_system_setpoints()
    assert "unavailable" in box.get_sensor_statistics()


def test_rules_baseline_beats_chance(tw):
    test = _test_set()
    hits = np.mean([rules_rank(tw, c.window)[0] == c.state for c in test])
    assert hits > 0.5


def test_test_set_is_balanced_and_labels_hidden_from_tools(tw):
    test = _test_set()
    assert len(test) == 15 * len(STATES)
    c = next(x for x in test if x.state == "xv101_throttled")
    box = Toolbox(tw, c.window, c.setpoint)
    text = "".join(box.call(n, {"tags": []}) for n in EVIDENCE_TOOLS)
    for s in STATES[1:]:
        assert s not in text


# ---- agent loop against a scripted fake client ----

def _block(kind, **kw):
    return SimpleNamespace(type=kind, **kw)


def _resp(*blocks, stop="tool_use"):
    usage = SimpleNamespace(input_tokens=10, output_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0)
    return SimpleNamespace(content=list(blocks), stop_reason=stop, stop_details=None, usage=usage, model="fake")


class FakeClient:
    def __init__(self, script):
        self.script = list(script)
        self.calls = []
        self.messages = self

    def create(self, **kw):
        self.calls.append({**kw, "messages": list(kw["messages"])})  # snapshot: the loop appends to the same list
        return self.script.pop(0)


def _run(monkeypatch, tw, script):
    fake = FakeClient(script)
    monkeypatch.setattr(llm, "claude", lambda: fake)
    c = next(x for x in _test_set() if x.state == "pt101_drift")
    return agent.diagnose(c, tw, "twin", llm.Usage()), fake


def test_agent_loop_records_diagnosis(monkeypatch, tw):
    script = [
        _resp(_block("tool_use", id="1", name="get_physics_residuals", input={})),
        _resp(_block("tool_use", id="2", name="submit_diagnosis", input={"ranking": ["pt101_drift", "impeller_wear", "normal"], "confidence": 0.8, "justification": "fcv residual negative"})),
    ]
    r, fake = _run(monkeypatch, tw, script)
    assert r.error is None and r.top1 and r.confidence == 0.8
    assert [c["name"] for c in r.calls] == ["get_physics_residuals"]
    # the tool result went back in the next request
    last = fake.calls[1]["messages"][-1]["content"][0]
    assert last["type"] == "tool_result" and "Physics residuals" in last["content"]


def test_agent_rejects_bad_ranking_then_accepts(monkeypatch, tw):
    script = [
        _resp(_block("tool_use", id="1", name="submit_diagnosis", input={"ranking": ["pt101_drift", "pt101_drift", "normal"], "confidence": 0.5, "justification": ""})),
        _resp(_block("tool_use", id="2", name="submit_diagnosis", input={"ranking": ["impeller_wear", "pt101_drift", "normal"], "confidence": 0.5, "justification": ""})),
    ]
    r, fake = _run(monkeypatch, tw, script)
    assert fake.calls[1]["messages"][-1]["content"][0]["is_error"] is True
    assert r.ranking[0] == "impeller_wear" and not r.top1 and r.top2


def test_agent_enforces_tool_budget(monkeypatch, tw):
    script = [_resp(_block("tool_use", id=str(i), name="get_sensor_statistics", input={"tags": []})) for i in range(11)]
    script.append(_resp(_block("tool_use", id="s", name="submit_diagnosis", input={"ranking": ["normal", "pt101_drift", "cavitation"], "confidence": 0.3, "justification": ""})))
    r, fake = _run(monkeypatch, tw, script)
    assert len(r.calls) == agent.MAX_EVIDENCE_CALLS
    assert fake.calls[11]["messages"][-1]["content"][0]["is_error"] is True


def test_agent_records_refusal(monkeypatch, tw):
    r, _ = _run(monkeypatch, tw, [_resp(stop="refusal")])
    assert r.error.startswith("refusal") and not r.ranking


def test_conditions_separate_tools_and_rules():
    from plantrca.prompt import system_prompt
    from plantrca.tools import CONDITION_TOOLS

    rule = "valve-characteristic residual means FCV-101 is more closed"
    assert rule not in system_prompt("twin") and rule in system_prompt("twin+rules")
    stats = system_prompt("stats")
    assert "residual" not in stats.lower() and "get_physics_residuals" not in stats and "get_physics_residuals" not in CONDITION_TOOLS["stats"]
    assert "get_physics_residuals" in CONDITION_TOOLS["twin"]


def test_stats_agent_cannot_call_physics(monkeypatch, tw):
    script = [
        _resp(_block("tool_use", id="1", name="get_physics_residuals", input={})),
        _resp(_block("tool_use", id="2", name="submit_diagnosis", input={"ranking": ["normal", "pt101_drift", "cavitation"], "confidence": 0.3, "justification": ""})),
    ]
    fake = FakeClient(script)
    monkeypatch.setattr(llm, "claude", lambda: fake)
    c = _test_set()[0]
    r = agent.diagnose(c, tw, "stats", llm.Usage())
    assert r.calls == [] and fake.calls[1]["messages"][-1]["content"][0]["is_error"] is True
    assert {t["name"] for t in fake.calls[0]["tools"]} == {"get_system_setpoints", "get_sensor_statistics", "get_sensor_correlations", "get_temporal_signatures", "submit_diagnosis"}


def test_judge_sees_agent_evidence_but_not_label(tw):
    from plantrca import judge as J

    case = next(c for c in _test_set() if c.state == "pt101_drift")
    box = Toolbox(tw, case.window, case.setpoint)
    out = box.call("get_physics_residuals", {})
    row = dict(case=case.id, state=case.state, condition="twin", model="claude-sonnet-5-5", repeat=0,
               ranking=["pt101_drift", "impeller_wear", "normal"], confidence=0.8,
               justification="PT-101 reads low against the pump curve.",
               calls=[{"name": "get_physics_residuals", "input": {}, "output": out}])
    msg = J.user_message(row, case)
    assert out in msg and "PT-101 reads low" in msg
    # The ranking names states, so check the label fields themselves stay out.
    for leak in ("twin", "claude", "severity", case.id):
        assert leak not in msg and leak not in J.SYSTEM and leak not in J.system_prompt("twin+both")

    raw = dict(row, condition="raw", calls=[])
    msg = J.user_message(raw, case)
    assert "minute,PT-100" in msg and "Summary computed from that table" in msg and "PT-101 about 85 psi" in msg
    assert f"{case.window[:, IDX['PT-101']].mean():.2f}" in msg


def test_judge_summary_counts_grounded():
    from plantrca.judge import Claim, Grading, summarize

    ok = Claim(claim="a", verdict="supported", note="")
    bad = Claim(claim="b", verdict="contradicted", note="")
    assert summarize(Grading(claims=[ok, ok], ranking_follows=True, ranking_note=""))["grounded"]
    s = summarize(Grading(claims=[ok, bad], ranking_follows=False, ranking_note=""))
    assert not s["grounded"] and s["contradicted"] == 1 and not s["ranking_follows"]
    assert not summarize(Grading(claims=[], ranking_follows=True, ranking_note=""))["grounded"]


# ---- PRONTO (skipped unless data/pronto/ holds the CSVs) ----

def _pronto():
    from plantrca import pronto as P

    if not (P.DATA / "Testday2_merged.csv").exists():
        pytest.skip("PRONTO data not downloaded")
    train, test = P.split(P.load_windows())
    return P, train, test


def test_pronto_split_is_balanced_and_disjoint():
    P, train, test = _pronto()
    counts = {s: sum(c.state == s for c in test) for s in P.STATES}
    assert len(set(counts.values())) == 1 and counts["normal"] >= 20
    assert not {c.id for c in train} & {c.id for c in test}
    assert all(c.state == "normal" for c in train)


def test_pronto_tools_hide_labels_and_warn_off_envelope():
    P, train, test = _pronto()
    ref = P.Reference(train)
    for c in test:
        box = P.Toolbox(ref, c)
        out = "\n".join(box.call(n, {"tags": []} if "tags" in str(P.EVIDENCE_TOOLS[n]) else {}) for n in P.CONDITION_TOOLS["stats"])
        assert not any(s in out for s in P.STATES[1:]) and c.id not in out
    slug = next(c for c in test if c.state == "slugging")
    assert "[WARNING]" in P.Toolbox(ref, slug).get_system_setpoints()


def test_pronto_agent_cannot_call_station_tools(monkeypatch):
    P, train, test = _pronto()
    script = [
        _resp(_block("tool_use", id="1", name="get_physics_residuals", input={})),
        _resp(_block("tool_use", id="2", name="submit_diagnosis", input={"ranking": ["normal", "slugging", "air_leakage"], "confidence": 0.5, "justification": "x"})),
    ]
    fake = FakeClient(script)
    monkeypatch.setattr(llm, "claude", lambda: fake)
    r = P.diagnose(test[0], P.Reference(train), "stats", llm.Usage())
    assert r.error is None and r.calls == []
    assert fake.calls[1]["messages"][-1]["content"][0]["is_error"]
    assert "get_physics_residuals" not in str(fake.calls[0]["tools"])


def test_agent_never_sees_the_label():
    """Case ids carry the true state; the agent's first message must not."""
    from plantrca.agent import user_message
    from plantrca.dataset import dev_set, fresh_set, test_set

    for case in test_set() + fresh_set() + dev_set():
        for cond in ("raw", "twin"):
            msg = user_message(case, cond)
            assert case.id not in msg
            assert not any(s in msg for s in STATES if s != "normal")
            assert "normal-" not in msg
