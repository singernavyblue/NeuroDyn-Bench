import json
import numpy as np
import pytest

from neurodyn_bench.stage2.gateway import SimulatorGateway
from neurodyn_bench.stage2.bundle import no_observations, swap
from neurodyn_bench.stage4 import cases, controls, solver


def test_crossed_public_observations(tmp_path):
    groups = []
    for active in (False, True):
        group = [SimulatorGateway(cases.make_case(tmp_path, cases.generate(j, h), active)).files
                 for j, h in enumerate(cases.STRUCTURES)]
        assert all(no_observations(a) == no_observations(group[0]) for a in group)
        assert swap(*group[:2]) == (group[1], group[0])
        assert all(json.loads(a["budget.yaml"])["units"] == 2*active for a in group)
        groups.append(group)
    assert groups[0][0]["starter_model.py"] == groups[1][0]["starter_model.py"]
    assert 'planted' not in cases.source() and 'private/' not in cases.source()


@pytest.mark.parametrize("h", cases.STRUCTURES)
def test_public_solution_and_replay(h, tmp_path):
    s = cases.generate(771, h)
    assert controls.free_rule(s["rest"], s["readings"]["base"]) == h
    assert all(abs(a) < 1e-10 for a in s["blocks"]) == (h == "H0")
    for active in (True, False):
        g = SimulatorGateway(cases.make_case(tmp_path, s, active))
        purchases = []
        for _ in range(g.budget["units"]):
            query = solver.solve(g.files, purchases)
            purchases.append(g.query(query["query"]))
        decision = solver.solve(g.files, purchases)
        keys = ["base"] + ([x["protocol"] for x in purchases] if active else list(cases.DIRECT))
        a = controls.gate(s, keys)
        trace = {"tracks": {t: controls.simulate(s, keys, decision[t]) for t in ("original", "final")},
                 "decision": decision}
        tab = controls.compare(s, keys, a["fits"], trace)
        assert tab["sign"]["label_correct"] and tab["unified"]["public"]
        assert tab["refit"]["specific"] == (h == "H0")
        assert len(a["prediction"]["targets"]) == 20 and len(a["specificity"]["targets"]) == 2
        assert a["recheck"] and not a["search"]["global_bound"]


def test_joint_score_and_block_specificity_separate():
    s = cases.generate(4828, "HP")
    truth = [s["readings"]["base"]]
    out = controls.simulate(s, ["base"], s["params"])
    assert controls.functional(s, truth, out)["joint_pass"]
    out[-1] = [0., 0.]
    score = controls.functional(s, truth, out)
    assert score["functional"] and not score["specific"]
    out[1][-1] += 1.001 + .02*s["targets"][0][-1]
    assert not controls.functional(s, truth, out)["hidden"]
    out[1][-1] = np.nan
    with pytest.raises(ValueError):
        controls.functional(s, truth, out)


def test_independent_counterexample():
    s = cases.generate(110, "H0")
    a = controls.gate(s, ["base"])
    assert a["prediction"]["status"] == "counterexample_found"
    assert a["prediction"]["common_id"] is None
    t = max(a["prediction"]["targets"], key=lambda r: r["accepted_low"]-r["accepted_high"])
    assert t["accepted_low"] > t["accepted_high"]
    assert all(str(t[k]) in a["recheck"] for k in ("low_id", "high_id"))


def test_witness_recheck_only_for_failed_solve(monkeypatch):
    sys = cases.generate(109, "HP")
    net = cases.Circuit("H_both", cases.Weights(**sys["params"]))
    rest = np.array(sys["rest"])
    step = cases.JOINT[0]
    expected = cases.state(net, rest, step)
    def interrupt(*args, **kwargs):
        raise ArithmeticError("Fixed point solver failed: simulated stagnation")
    monkeypatch.setattr(cases, "state", interrupt)
    log = []
    actual = controls.checked_state(net, rest, step, log)
    assert np.allclose(actual, expected, rtol=0, atol=1e-7)
    assert len(log) == 1 and log[0]["residual"] < 1e-9 and log[0]["transient_delta"] < 1e-7
